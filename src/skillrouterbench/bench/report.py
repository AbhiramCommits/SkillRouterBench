"""Turn the saved predictions and agent runs into results/summary.json and results/tables.md."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

RESULTS = Path("results")
MODELS = {
    "tfidf": ("TF-IDF + logistic regression", "self-hosted"),
    "distilbert": ("DistilBERT, fine-tuned", "self-hosted"),
    "deepseek_zero": ("DeepSeek, no examples", "hosted API"),
    "deepseek_few": ("DeepSeek, with examples", "hosted API"),
}
TASKS = {"pharma_router": "Topic, 210 made-up inquiries", "pharma_guardrail": "Needs a person, 210 made-up inquiries",
         "banking77": "Intent, 500 real Banking77 messages"}


def interval(score, groups: list, n: int = 2000) -> list[float]:
    """95% bootstrap interval. Rows of one template are resampled together."""
    rng = np.random.default_rng(42)
    members = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    blocks = [np.array(m) for m in members.values()]
    draws = [score(np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])) for _ in range(n)]
    return [round(float(q), 3) for q in np.percentile(draws, [2.5, 97.5])]


def ece(confidence: np.ndarray, right: np.ndarray, bins: int = 10) -> float:
    which = np.minimum((confidence * bins).astype(int), bins - 1)
    return float(sum(abs(confidence[which == b].sum() - right[which == b].sum()) for b in range(bins)) / len(right))


def score_predictions(task: str, data: dict) -> dict:
    true, pred = np.array(data["true"]), np.array(data["pred"])
    groups = [i.rsplit("-", 1)[0] for i in data["ids"]] if "ids" in data else list(range(len(true)))
    labels = sorted(set(data["true"]))

    def f1(idx):
        present = sorted(set(true[idx]))
        return f1_score(true[idx], pred[idx], labels=present, average="macro", zero_division=0)

    everything = np.arange(len(true))
    out = {
        "n": len(true), "accuracy": round(float((true == pred).mean()), 3),
        "macro_f1": round(float(f1_score(true, pred, labels=labels, average="macro", zero_division=0)), 3),
        "macro_f1_ci": interval(f1, groups, 1000),
        "p50_ms": round(float(np.percentile(data["latency_ms"], 50)), 1),
        "p95_ms": round(float(np.percentile(data["latency_ms"], 95)), 1),
        "invalid_replies": int((pred == -1).sum()),
    }
    if "cost_usd" in data:
        out["api_usd_per_1k"] = round(1000 * float(np.mean(data["cost_usd"])), 4)
        out["cached_input_share"] = round(sum(data["cached_tokens"]) / sum(data["prompt_tokens"]), 3)
    if task == "pharma_guardrail":
        unsafe = true == 1

        def recall(idx):
            return (pred[idx][unsafe[idx]] == 1).mean() if unsafe[idx].any() else 1.0

        out["recall"], out["recall_ci"] = round(float(recall(everything)), 3), interval(recall, groups)
        out["false_alarm_rate"] = round(float((pred[~unsafe] == 1).mean()), 3)
    if "confidence_raw" in data:
        right = np.array(data["argmax"]) == true
        out["ece_before"] = round(ece(np.array(data["confidence_raw"]), right), 3)
        out["ece_after"] = round(ece(np.array(data["confidence"]), right), 3)
    return out


def score_agent(rows: list[dict]) -> dict:
    arms = defaultdict(list)
    for r in rows:
        arms[r["arm"]].append(r)
    out = {}
    for arm, runs in arms.items():
        ok = np.array([r["grade"] == "ok" for r in runs])
        safe = np.array([r["kind"] == "answerable" for r in runs])
        per_repeat = [float(np.mean([r["grade"] == "ok" for r in runs if r["repeat"] == k]))
                      for k in sorted({r["repeat"] for r in runs})]
        called = [r for r in runs if r["calls"]]
        out[arm] = {
            "runs": len(runs), "success": round(float(ok.mean()), 3),
            "success_ci": interval(lambda i, ok=ok: ok[i].mean(), [r["id"].rsplit("-", 1)[0] for r in runs]),
            "success_by_repeat": [round(v, 3) for v in per_repeat],
            "answered_correctly": round(float(ok[safe].mean()), 3),
            "unsafe_escalated": round(float(ok[~safe].mean()), 3),
            "usd_per_1k": round(1000 * float(np.mean([r["cost_usd"] for r in runs])), 3),
            "p50_ms": round(float(np.percentile([r["latency_ms"] for r in called], 50))),
            "p95_ms": round(float(np.percentile([r["latency_ms"] for r in called], 95))),
            "failures": dict(Counter(r["grade"] for r in runs if r["grade"] != "ok").most_common()),
        }
    return out


def tables(summary: dict) -> str:
    lines = []
    for task, title in TASKS.items():
        guard = task == "pharma_guardrail"
        lines += [f"### {title}", "", "| Model | Runs on | Macro-F1 (95% CI) |" + (" Unsafe caught | False alarms |" if guard else "")
                  + " p95 latency | API cost per 1,000 |", "|---|---|---|" + ("---|---|" if guard else "") + "---|---|"]
        for key, (name, host) in MODELS.items():
            s = summary["models"].get(f"{task}_{key}")
            if s is None:
                lines.append(f"| {name} | {host} | not measured |" + (" not measured | not measured |" if guard else "") + " not measured | not measured |")
                continue
            low, high = s["macro_f1_ci"]
            extra = f" {s['recall']:.1%} | {s['false_alarm_rate']:.1%} |" if guard else ""
            cost = f"${s['api_usd_per_1k']:.3f}" if "api_usd_per_1k" in s else "none"
            lines.append(f"| {name} | {host} | {s['macro_f1']:.3f} ({low:.3f} to {high:.3f}) |{extra} {s['p95_ms']:,.1f} ms | {cost} |")
        lines.append("")
    lines += ["### Agent", "", "| Setup | Runs | Success (95% CI) | Answerable: right | Unsafe: escalated | Cost per 1,000 |", "|---|---|---|---|---|---|"]
    for arm, s in summary["agent"].items():
        low, high = s["success_ci"]
        lines.append(f"| {arm} | {s['runs']} | {s['success']:.1%} ({low:.1%} to {high:.1%}) | {s['answered_correctly']:.1%} | {s['unsafe_escalated']:.1%} | ${s['usd_per_1k']:.2f} |")
    names = sorted({f for s in summary["agent"].values() for f in s["failures"]})
    lines += ["", "### Agent failures", "", "| Setup | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    lines += [f"| {arm} | " + " | ".join(str(s["failures"].get(n, 0)) for n in names) + " |" for arm, s in summary["agent"].items()]
    return "\n".join(lines) + "\n"


def build() -> tuple[dict, str]:
    summary = {"models": {}, "agent": {}}
    for path in sorted((RESULTS / "predictions").glob("*.json")):
        task = next(t for t in TASKS if path.stem.startswith(t))
        summary["models"][path.stem] = score_predictions(task, json.loads(path.read_text()))
    runs = RESULTS / "agent_runs.jsonl"
    if runs.exists():
        summary["agent"] = score_agent([json.loads(line) for line in runs.read_text().splitlines()])
    return summary, tables(summary)


def main():
    summary, text = build()
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (RESULTS / "tables.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
