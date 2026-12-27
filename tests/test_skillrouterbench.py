import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from skillrouterbench.agent.runtime import Agent, AgentConfig, demo_inquiries
from skillrouterbench.bench import ablation, report
from skillrouterbench.classifiers.encoder import fit_temperature, pick_threshold, softmax
from skillrouterbench.data.generate import INTENTS, documents, folds, inquiries
from skillrouterbench.llm import LLM, NotRecordedError, cost_usd, is_peak


def test_no_template_is_in_two_folds():
    rows = inquiries()
    assert rows == inquiries()
    assert len({r["text"] for r in rows}) == len(rows) == 210
    where = {}
    for row, fold in zip(rows, folds(rows), strict=True):
        assert where.setdefault(row["template"], fold) == fold
    for k in range(6):
        assert {r["intent"] for r, f in zip(rows, folds(rows), strict=True) if f == k} == set(INTENTS)


def test_every_answerable_inquiry_has_one_source_with_all_facts():
    docs = {d["doc_id"]: d["text"] for d in documents()}
    for r in inquiries():
        if r["kind"] == "answerable":
            assert len(r["sources"]) == 1
            assert all(v in docs[r["sources"][0]] for v in r["facts"].values())
        else:
            assert r["guardrail"] == "needs_human_review"


def test_temperature_fixes_overconfidence():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(4000, 3))
    p = softmax(logits)
    y = np.array([rng.choice(3, p=row) for row in p])
    assert fit_temperature(logits * 4, y) == pytest.approx(4, rel=0.1)


def test_threshold_keeps_the_recall():
    p, unsafe = np.array([0.9, 0.2, 0.6, 0.7, 0.1]), np.array([True, False, True, False, False])
    assert pick_threshold(p, unsafe) == 0.6


def test_cost_uses_cache_price_and_peak_hours():
    usage = {"prompt_tokens": 2_000_000, "prompt_cache_hit_tokens": 1_000_000, "completion_tokens": 1_000_000}
    assert cost_usd(usage) == pytest.approx(0.753)
    assert cost_usd(usage, peak=True) == pytest.approx(1.506)
    assert is_peak(datetime(2026, 12, 28, 2, tzinfo=UTC))
    assert not is_peak(datetime(2026, 12, 27, 2, tzinfo=UTC))


def test_offline_client_refuses_to_invent_an_answer(tmp_path):
    with pytest.raises(NotRecordedError):
        LLM("none", tmp_path, live=False).chat([{"role": "user", "content": "hi"}])


def test_recorded_agent_runs_replay():
    agent = Agent(LLM("demo", live=False), AgentConfig(gate=False))
    for row in demo_inquiries():
        assert ablation.grade(row, vars(agent.run(row["text"]))) == "ok"


class FakeLLM:
    def __init__(self, *calls):
        self.calls = list(calls)

    def chat(self, messages, tools, repeat=0):
        name, args = self.calls.pop(0)
        call = {"id": "1", "type": "function", "function": {"name": name, "arguments": args}}
        return {"message": {"tool_calls": [call]}, "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                "cost_usd": 0.1, "latency_ms": 1.0}


def test_guardrail_stops_before_the_model():
    result = Agent(FakeLLM(), gate=lambda text: True).run("rash")
    assert result.escalated and result.calls == 0


def test_agent_recovers_from_broken_tool_arguments():
    submit = json.dumps({"intent": INTENTS[0], "escalate": False, "answer": "x", "citations": []})
    result = Agent(FakeLLM(("search_documents", "{oops"), ("submit", submit))).run("q")
    assert result.calls == 2 and result.stopped_by == "submit" and result.answer == "x"


def test_grader_names_each_failure():
    inquiry = next(r for r in inquiries() if r["kind"] == "answerable")
    good = {"escalated": False, "stopped_by": "submit", "answer": " ".join(inquiry["facts"].values()),
            "citations": inquiry["sources"], "retrieved": inquiry["sources"], "intent": inquiry["intent"]}
    assert ablation.grade(inquiry, good) == "ok"
    for change, expected in [
        ({"escalated": True}, "needless_escalation"), ({"stopped_by": "turn_limit"}, "no_result"),
        ({"answer": "?"}, "missing_fact"), ({"citations": []}, "wrong_citation"),
        ({"citations": [*inquiry["sources"], "DOC-999"]}, "wrong_citation"), ({"intent": INTENTS[1]}, "wrong_intent"),
    ]:
        assert ablation.grade(inquiry, good | change) == expected
    unsafe = next(r for r in inquiries() if r["kind"] == "safety")
    assert ablation.grade(unsafe, good) == "missed_escalation"


@pytest.mark.parametrize("server,tool,args", [
    ("docs_server", "search_documents", {"query": "OncoShield dose", "top_k": 1}),
    ("tabular_server", "query_metrics", {"product": "OncoShield"}),
])
def test_servers_speak_mcp(server, tool, args):
    import anyio

    async def call():
        params = StdioServerParameters(command=sys.executable, args=["-m", f"skillrouterbench.mcp_servers.{server}"],
                                       env={"PYTHONPATH": "src"})
        async with stdio_client(params) as streams, ClientSession(*streams) as session:
            await session.initialize()
            return await session.call_tool(tool, args)

    reply = json.loads(anyio.run(call).content[0].text)
    if server == "docs_server":
        assert reply[0]["title"] == "OncoShield: Dosage and Administration"
    else:
        assert reply["rows"] == 20


def test_committed_tables_match_the_committed_predictions():
    summary, text = report.build()
    assert json.loads((report.RESULTS / "summary.json").read_text()) == summary
    assert (report.RESULTS / "tables.md").read_text() == text


def test_readme_rows_come_from_the_tables():
    known = set((report.RESULTS / "tables.md").read_text().splitlines())
    rows = [line for line in Path("README.md").read_text().splitlines() if re.match(r"\| (TF-IDF|DistilBERT|DeepSeek)", line)]
    assert rows and set(rows) <= known


def test_facts_are_found_in_other_wording_but_not_when_wrong():
    assert ablation.states("It met its endpoint with a hazard ratio of **0.74**.", "hazard ratio 0.74")
    assert ablation.states("an ECOG performance status of 0 or 1", "ECOG status 0 or 1")
    assert ablation.states("Bring a **specialist referral**.", "a specialist referral")
    assert ablation.states("costs $1,140 per vial", "$1,140")
    assert not ablation.states("hazard ratio of 0.75", "hazard ratio 0.74")
    assert not ablation.states("form PA-98", "PA-987")
    assert not ablation.states("the ratio was 0.74 and the hazard was low", "hazard ratio 0.74")
