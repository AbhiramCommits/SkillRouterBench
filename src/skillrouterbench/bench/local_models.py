"""Train and test the self-hosted classifiers. Writes predictions, not scores.

Pharma inquiries: six folds, each testing wording the model never saw, with the
next fold as validation data for temperature and threshold.
Banking77: the official training split, tested on a fixed random test sample.
"""

import argparse
import json
import os
import platform
from pathlib import Path

import numpy as np
import torch

from skillrouterbench.classifiers.encoder import (
    EncoderModel,
    TfidfModel,
    fit_temperature,
    latency_ms,
    pick_threshold,
    softmax,
)
from skillrouterbench.data import banking
from skillrouterbench.data.generate import INTENTS, REVIEW, folds, inquiries

GUARD = ["allow", REVIEW]


def build(kind: str, labels: list[str], epochs: int, seed: int):
    return TfidfModel(labels) if kind == "tfidf" else EncoderModel(labels, epochs, seed)


def pharma(kind: str, task: str, epochs: int, save: Path | None = None) -> dict:
    rows = inquiries()
    labels, field = (INTENTS, "intent") if task == "router" else (GUARD, "guardrail")
    y = np.array([labels.index(r[field]) for r in rows])
    texts = np.array([r["text"] for r in rows])
    fold = np.array(folds(rows))
    raw, scaled = np.zeros((len(rows), len(labels))), np.zeros((len(rows), len(labels)))
    pred, temperatures, thresholds, times = np.zeros(len(rows), int), [], [], []
    for k in range(6):
        test, val = fold == k, fold == (k + 1) % 6
        train = ~(test | val)
        model = build(kind, labels, epochs, seed=k).fit(list(texts[train]), y[train])
        val_logits, logits = model.logits(list(texts[val])), model.logits(list(texts[test]))
        t = fit_temperature(val_logits, y[val])
        raw[test], scaled[test] = softmax(logits), softmax(logits, t)
        pred[test] = scaled[test].argmax(1)
        temperatures.append(t)
        if task == "guardrail":
            cut = pick_threshold(softmax(val_logits, t)[:, 1], y[val] == 1)
            pred[test] = (scaled[test][:, 1] >= cut).astype(int)
            thresholds.append(cut)
        if k == 0:
            times = latency_ms(model, list(texts[test]) * 3)
            if save is not None and kind == "distilbert":
                model.save(save / task, t, thresholds[0] if thresholds else None)
    return {
        "ids": [r["id"] for r in rows], "labels": labels, "true": y.tolist(), "pred": pred.tolist(),
        "confidence_raw": raw.max(1).round(5).tolist(), "confidence": scaled.max(1).round(5).tolist(),
        "argmax": scaled.argmax(1).tolist(), "temperatures": temperatures, "thresholds": thresholds,
        "latency_ms": np.round(times, 3).tolist(),
    }


def banking77(kind: str, epochs: int, limit: int | None) -> dict:
    train, test = banking.load("train")[:limit], banking.test_sample()
    labels = sorted({r["intent"] for r in banking.load("train")})
    model = build(kind, labels, epochs, seed=0).fit([r["text"] for r in train], [labels.index(r["intent"]) for r in train])
    texts = [r["text"] for r in test]
    p = softmax(model.logits(texts))
    return {
        "labels": labels, "true": [labels.index(r["intent"]) for r in test], "pred": p.argmax(1).tolist(),
        "confidence": p.max(1).round(5).tolist(), "latency_ms": np.round(latency_ms(model, texts[:200]), 3).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["tfidf", "distilbert"])
    parser.add_argument("--data", nargs="+", default=["pharma", "banking77"])
    parser.add_argument("--epochs", type=int, default=0, help="override, for a quick test")
    parser.add_argument("--limit", type=int, help="Banking77 training messages, for a quick test")
    parser.add_argument("--save", type=Path, help="keep the first fold's encoders here for the service")
    parser.add_argument("--out", type=Path, default=Path("results/predictions"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    machine = {"cpu": cpu_name(), "cores": os.cpu_count(), "torch": torch.__version__}
    for kind in args.models:
        for task in ("router", "guardrail") if "pharma" in args.data else ():
            write(args.out / f"pharma_{task}_{kind}.json", pharma(kind, task, args.epochs or 15, args.save), machine)
        if "banking77" in args.data:
            write(args.out / f"banking77_{kind}.json", banking77(kind, args.epochs or 4, args.limit), machine)


def cpu_name() -> str:
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def write(path: Path, result: dict, machine: dict):
    path.write_text(json.dumps({**result, "machine": machine}) + "\n")
    print(path, "accuracy", round(float(np.mean(np.array(result["true"]) == np.array(result["pred"]))), 3), flush=True)


if __name__ == "__main__":
    main()
