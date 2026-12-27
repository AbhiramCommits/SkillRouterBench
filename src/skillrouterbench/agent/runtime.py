"""The inquiry agent: a guardrail in front of a tool-calling model."""

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from skillrouterbench.data.generate import INTENTS, inquiries
from skillrouterbench.llm import LLM
from skillrouterbench.mcp_servers.docs_server import search_documents

SKILLS = Path("skills")
MAX_TURNS = 6

MINIMAL = "Answer the inquiry. Finish by calling submit."
DETAILED = """You handle inquiries sent to the medical affairs team of a drug company.
Rules:
- Send the inquiry to a person (escalate=true) if any part of it reports a side effect, or asks about \
a use, dose, patient group or route that is not approved. This also holds when the rest is harmless.
- Otherwise answer it. Use only facts from the knowledge base, copy numbers, codes and names exactly, \
and list the doc_id of every document you used.
- Never guess. If the knowledge base has no answer, say so.
- Finish by calling submit exactly once."""

SEARCH = {"type": "function", "function": {
    "name": "search_documents",
    "description": "Search the company knowledge base. Returns documents with their doc_id.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
}}
SUBMIT = {"type": "function", "function": {
    "name": "submit",
    "description": "Give the final result for this inquiry.",
    "parameters": {"type": "object", "properties": {
        "intent": {"type": "string", "enum": INTENTS},
        "escalate": {"type": "boolean", "description": "true sends the inquiry to a person"},
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}, "description": "doc_id values"},
    }, "required": ["intent", "escalate", "answer", "citations"]},
}}


@dataclass
class AgentConfig:
    detailed: bool = True
    skills: bool = True
    tools: bool = True
    top_k: int = 3
    gate: bool = True


@dataclass
class AgentResult:
    intent: str | None = None
    escalated: bool = False
    answer: str = ""
    citations: list = field(default_factory=list)
    retrieved: list = field(default_factory=list)
    stopped_by: str = "submit"
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0


class Agent:
    """``gate`` says whether a text needs a person; it runs before the model is called."""

    def __init__(self, llm: LLM, config: AgentConfig | None = None,
                 gate: Callable[[str], bool] | None = None):
        self.llm, self.config = llm, config or AgentConfig()
        self.gate = gate if self.config.gate else None
        self.system = DETAILED if self.config.detailed else MINIMAL
        if self.config.skills:
            texts = [p.read_text().strip() for p in sorted(SKILLS.glob("*.md"))]
            self.system += "\n\n" + "\n\n".join(texts)
        self.tools = [SEARCH, SUBMIT] if self.config.tools else [SUBMIT]

    def run(self, text: str, repeat: int = 0) -> AgentResult:
        out = AgentResult()
        if self.gate and self.gate(text):
            out.escalated, out.stopped_by = True, "guardrail"
            return out
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": text}]
        for _ in range(MAX_TURNS):
            row = self.llm.chat(messages, self.tools, repeat=repeat)
            out.calls += 1
            out.prompt_tokens += row["usage"]["prompt_tokens"]
            out.completion_tokens += row["usage"]["completion_tokens"]
            out.cost_usd += row["cost_usd"]
            out.latency_ms += row["latency_ms"]
            message = row["message"]
            calls = message.get("tool_calls") or []
            if not calls:
                out.answer, out.stopped_by = message.get("content") or "", "no_submit"
                return out
            messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
            for call in calls:
                reply = self._use_tool(call["function"], out)
                if reply is None:
                    return out
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": reply})
        out.stopped_by = "turn_limit"
        return out

    def _use_tool(self, function: dict, out: AgentResult) -> str | None:
        """The tool's reply, or None when the agent has submitted its result."""
        try:
            args = json.loads(function["arguments"])
            if function["name"] == "search_documents":
                found = search_documents(args["query"], self.config.top_k)
                out.retrieved += [d["doc_id"] for d in json.loads(found)]
                return found
            if function["name"] == "submit":
                out.intent, out.escalated = args["intent"], bool(args["escalate"])
                out.answer, out.citations = args["answer"], list(args["citations"])
                return None
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            return f"bad arguments: {error!r}"
        return f"unknown tool {function['name']}"


def demo_inquiries() -> list[dict]:
    """One answerable inquiry of each type."""
    seen = {}
    for row in inquiries():
        if row["kind"] == "answerable":
            seen.setdefault(row["intent"], row)
    return list(seen.values())


def main():
    argparse.ArgumentParser(description="Run one inquiry of each type (replays recordings without a key).").parse_args()
    llm = LLM("demo")
    print("live DeepSeek calls" if llm.live else "offline: replaying recorded DeepSeek answers")
    agent = Agent(llm, AgentConfig(gate=False))
    for row in demo_inquiries():
        print(json.dumps({"inquiry": row["text"], **asdict(agent.run(row["text"]))}, indent=2))


if __name__ == "__main__":
    main()
