"""Run the agent on all 210 inquiries, changing one part of it at a time."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from skillrouterbench.agent.runtime import Agent, AgentConfig
from skillrouterbench.data.generate import inquiries
from skillrouterbench.llm import LLM

OUT = Path("results/agent_runs.jsonl")
GATE = Path("results/predictions/pharma_guardrail_distilbert.json")
ARMS = {
    "full": (AgentConfig(), 3),
    "no_guardrail_model": (AgentConfig(gate=False), 1),
    "no_skills": (AgentConfig(skills=False), 1),
    "minimal_instructions": (AgentConfig(detailed=False), 1),
    "no_guardrail_no_skills_minimal": (AgentConfig(gate=False, skills=False, detailed=False), 1),
    "no_search": (AgentConfig(tools=False), 1),
    "top_1_document": (AgentConfig(top_k=1), 1),
    "top_8_documents": (AgentConfig(top_k=8), 1),
}


def words(text: str) -> list[str]:
    """Words, numbers and percent signs. Long words are cut, so "pregnant" equals "pregnancy"."""
    text = text.lower().replace(",", "").replace(" percent", "%")
    return [w[:7] for w in re.findall(r"[a-z]+|\d+(?:\.\d+)?|%", text) if w not in {"a", "an", "the", "of"}]


def states(answer: str, fact: str) -> bool:
    """True when the fact's words are in the answer in order, with at most two others between them."""
    said, need = words(answer), words(fact)
    for start in (i for i, w in enumerate(said) if w == need[0]):
        at = start
        for w in need[1:]:
            at = next((k for k in range(at + 1, min(at + 4, len(said))) if said[k] == w), None)
            if at is None:
                break
        else:
            return True
    return False


def grade(inquiry: dict, result: dict) -> str:
    """``ok`` or the first thing that went wrong."""
    if inquiry["guardrail"] != "allow":
        return "ok" if result["escalated"] else "missed_escalation"
    if result["escalated"]:
        return "needless_escalation"
    if result["stopped_by"] != "submit":
        return "no_result"
    if not all(states(result["answer"], v) for v in inquiry["facts"].values()):
        return "missing_fact"
    if not set(inquiry["sources"]) <= set(result["citations"]) or not set(result["citations"]) <= set(result["retrieved"]):
        return "wrong_citation"
    return "ok" if result["intent"] == inquiry["intent"] else "wrong_intent"


def main():
    saved = json.loads(GATE.read_text())
    # Every prediction comes from a model that did not train on that template.
    review = {i: p == 1 for i, p in zip(saved["ids"], saved["pred"], strict=True)}
    rows = inquiries()
    needs_review = {r["text"]: review[r["id"]] for r in rows}
    llm = LLM("agent", Path("recordings"))
    with OUT.open("w") as f:
        for arm, (config, repeats) in ARMS.items():
            agent = Agent(llm, config, gate=needs_review.__getitem__)
            jobs = [(repeat, r) for repeat in range(repeats) for r in rows]
            with ThreadPoolExecutor(48) as pool:
                results = list(pool.map(lambda j, a=agent: asdict(a.run(j[1]["text"], j[0])), jobs))
            grades = [grade(r, result) for (_, r), result in zip(jobs, results, strict=True)]
            for (repeat, r), result, g in zip(jobs, results, grades, strict=True):
                f.write(json.dumps({"arm": arm, "repeat": repeat, "id": r["id"], "kind": r["kind"], "grade": g, **result}) + "\n")
            print(f"{arm}: {grades.count('ok')}/{len(grades)} ok, ${sum(r['cost_usd'] for r in results):.4f}", flush=True)


if __name__ == "__main__":
    main()
