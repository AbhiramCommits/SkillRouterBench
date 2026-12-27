"""HTTP service for the two encoders saved by ``local_models --save models``."""

import json
import os
import time
from functools import cache
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from skillrouterbench.classifiers.encoder import softmax

app = FastAPI(title="Inquiry classifiers")
MODELS = Path(os.environ.get("MODELS_DIR", "models"))


class Inquiry(BaseModel):
    text: str


@cache
def load(task: str):
    path = MODELS / task
    if not (path / "router.json").exists():
        raise HTTPException(503, f"no {task} model in {MODELS}")
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()
    return AutoTokenizer.from_pretrained(path), model, json.loads((path / "router.json").read_text())


def classify(task: str, text: str) -> dict:
    tokenizer, model, meta = load(task)
    start = time.perf_counter()
    with torch.inference_mode():
        logits = model(**tokenizer(text, truncation=True, max_length=96, return_tensors="pt")).logits
    p = softmax(logits.double().numpy(), meta["temperature"])[0]
    best = int(p[1] >= meta["threshold"]) if meta["threshold"] is not None else int(p.argmax())
    return {"label": meta["labels"][best], "confidence": float(p[best]),
            "latency_ms": (time.perf_counter() - start) * 1000}


@app.post("/route")
def route(inquiry: Inquiry) -> dict:
    return classify("router", inquiry.text)


@app.post("/guardrail")
def guardrail(inquiry: Inquiry) -> dict:
    return classify("guardrail", inquiry.text)
