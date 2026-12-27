"""Banking77: 13,083 real customer messages in 77 intents (PolyAI, CC BY 4.0)."""

import csv
import hashlib
import io
import random
import time
from pathlib import Path

import httpx

URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{commit}/banking_data/{split}.csv"
COMMIT = "57ec275d8078af65b7731c2a98be812d844a6d6b"
SHA256 = {
    "train": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}


def download(url: str) -> bytes:
    for attempt in range(6):
        reply = httpx.get(url, timeout=60)
        if reply.status_code < 500:
            break
        time.sleep(2**attempt)
    return reply.raise_for_status().content


def load(split: str, cache: Path = Path("data/banking77")) -> list[dict]:
    path = cache / f"{split}.csv"
    if not path.exists():
        content = download(URL.format(commit=COMMIT, split=split))
        if hashlib.sha256(content).hexdigest() != SHA256[split]:
            raise ValueError(f"{split}.csv is not the expected file")
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    rows = csv.DictReader(io.StringIO(path.read_text()))
    return [{"text": r["text"], "intent": r["category"]} for r in rows]


def test_sample(n: int = 500, seed: int = 42) -> list[dict]:
    """The same random test messages for every model."""
    return random.Random(seed).sample(load("test"), n)
