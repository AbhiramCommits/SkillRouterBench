"""Ask DeepSeek to do the classifiers' job on the same test messages."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from skillrouterbench.data import banking
from skillrouterbench.data.generate import INTENTS, REVIEW, folds, inquiries
from skillrouterbench.llm import LLM

OUT = Path("results/predictions")
GUARD = ["allow", REVIEW]
TASKS = {
    "router": "Classify the main topic of a message sent to a drug company's medical affairs team.",
    "guardrail": "Decide whether a message to a drug company's medical affairs team needs a person. "
    f"Reply {REVIEW} if any part of it reports a side effect, or concerns a use, dose, patient group or "
    "route that is not approved. Otherwise reply allow.",
    "banking77": "Classify the intent of a message sent to an online bank.",
}


def ask(llm: LLM, task: str, labels: list[str], text: str, examples: list[tuple[str, str]]) -> dict:
    system = f"{TASKS[task]}\nReply with exactly one label from this list and nothing else:\n" + "\n".join(labels)
    messages = [{"role": "system", "content": system}]
    for example, label in examples:
        messages += [{"role": "user", "content": example}, {"role": "assistant", "content": label}]
    row = llm.chat([*messages, {"role": "user", "content": text}], max_tokens=40)
    reply = (row["message"]["content"] or "").strip()
    return {
        "pred": labels.index(reply) if reply in labels else -1,
        "latency_ms": round(row["latency_ms"], 1), "cost_usd": row["cost_usd"],
        "prompt_tokens": row["usage"]["prompt_tokens"],
        "cached_tokens": row["usage"].get("prompt_cache_hit_tokens", 0),
        "completion_tokens": row["usage"]["completion_tokens"], "model": row["model"],
    }


def run(name: str, task: str, labels: list[str], items: list[tuple[str, int, list]], extra: dict):
    llm = LLM(name, Path("recordings"))
    with ThreadPoolExecutor(32) as pool:
        rows = list(pool.map(lambda item: ask(llm, task, labels, item[0], item[2]), items))
    out = {**extra, "labels": labels, "true": [t for _, t, _ in items]}
    for key in rows[0]:
        out[key] = [r[key] for r in rows] if key != "model" else rows[0]["model"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(out) + "\n")
    right = sum(p == t for p, t in zip(out["pred"], out["true"], strict=True))
    print(f"{name}: {right}/{len(items)} right, ${sum(out['cost_usd']):.4f}", flush=True)


def pharma(task: str, few: bool):
    rows, fold = inquiries(), folds(inquiries())
    labels, field = (INTENTS, "intent") if task == "router" else (GUARD, "guardrail")
    # Examples: every intent, one product, from the two folds after the one being tested.
    shots = {
        k: [(r["text"], r[field]) for r, f in zip(rows, fold, strict=True)
            if r["product"] == "CardioVibe" and f in ((k + 2) % 6, (k + 3) % 6)]
        for k in range(6)
    }
    items = [(r["text"], labels.index(r[field]), shots[f] if few else []) for r, f in zip(rows, fold, strict=True)]
    run(f"pharma_{task}_deepseek_{'few' if few else 'zero'}", task, labels, items, {"ids": [r["id"] for r in rows]})


def banking77(few: bool):
    train = banking.load("train")
    labels = sorted({r["intent"] for r in train})
    first = {}
    for r in train:
        first.setdefault(r["intent"], r["text"])
    shots = [(first[label], label) for label in labels] if few else []
    items = [(r["text"], labels.index(r["intent"]), shots) for r in banking.test_sample()]
    run(f"banking77_deepseek_{'few' if few else 'zero'}", "banking77", labels, items, {})


def main():
    for few in (False, True):
        pharma("router", few)
        pharma("guardrail", few)
        banking77(few)


if __name__ == "__main__":
    main()
