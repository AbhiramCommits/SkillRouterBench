"""DistilBERT and TF-IDF classifiers with one interface: fit, then probabilities."""

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

BASE = "distilbert-base-uncased"


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """The temperature with the lowest negative log-likelihood on validation data."""

    def nll(log_t):
        p = softmax(logits, np.exp(log_t))[np.arange(len(y)), y]
        return -np.log(np.clip(p, 1e-12, 1)).mean()

    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def pick_threshold(p_review: np.ndarray, needs_review: np.ndarray, recall: float = 1.0) -> float:
    """The highest threshold that still catches ``recall`` of the validation positives."""
    positives = np.sort(p_review[needs_review])[::-1]
    return float(positives[int(np.ceil(recall * len(positives))) - 1])


class TfidfModel:
    def __init__(self, labels: list[str]):
        self.labels = labels

    def fit(self, texts, y):
        self.model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(alpha=0.1, max_iter=2000)
        ).fit(texts, y)
        return self

    def logits(self, texts) -> np.ndarray:
        out = np.full((len(texts), len(self.labels)), -20.0)
        out[:, self.model.classes_] = self.model.predict_log_proba(texts)
        return out


class EncoderModel:
    def __init__(self, labels: list[str], epochs: int, seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.labels, self.epochs, self.seed = labels, epochs, seed
        self.tokenizer = AutoTokenizer.from_pretrained(BASE)
        self.model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=len(labels))

    def _batch(self, texts):
        return self.tokenizer(list(texts), padding=True, truncation=True, max_length=96, return_tensors="pt")

    def fit(self, texts, y, batch=16, lr=5e-5):
        order = np.random.default_rng(self.seed)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        steps = self.epochs * int(np.ceil(len(texts) / batch))
        schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
        self.model.train()
        for _ in range(self.epochs):
            index = order.permutation(len(texts))
            for i in range(0, len(index), batch):
                chosen = index[i : i + batch]
                inputs = self._batch([texts[j] for j in chosen])
                loss = self.model(**inputs, labels=torch.tensor(np.asarray(y)[chosen])).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad()
        self.model.eval()
        return self

    @torch.inference_mode()
    def logits(self, texts) -> np.ndarray:
        parts = [self.model(**self._batch(texts[i : i + 32])).logits.numpy() for i in range(0, len(texts), 32)]
        return np.vstack(parts).astype(float)

    def save(self, path: Path, temperature: float, threshold: float | None):
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        meta = {"labels": self.labels, "temperature": temperature, "threshold": threshold}
        (path / "router.json").write_text(json.dumps(meta))


def latency_ms(model, texts) -> list[float]:
    """Time of one message at a time, after a short warmup."""
    model.logits(texts[:5])
    out = []
    for text in texts:
        start = time.perf_counter()
        model.logits([text])
        out.append((time.perf_counter() - start) * 1000)
    return out
