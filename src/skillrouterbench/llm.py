"""DeepSeek chat client that records every live answer and can replay it offline."""

import hashlib
import json
import os
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"
RECORDINGS = Path("fixtures/deepseek")

# US dollars per million tokens, off-peak, from api-docs.deepseek.com on 2026-12-27.
# Peak hours (Monday to Friday, 01-04 and 06-10 UTC) cost twice as much.
PRICE = {"cache_hit": 0.003, "cache_miss": 0.15, "output": 0.60}


class NotRecordedError(LookupError):
    """There is no API key and no recording of this exact request."""


def is_peak(now: datetime) -> bool:
    return now.weekday() < 5 and (1 <= now.hour < 4 or 6 <= now.hour < 10)


def cost_usd(usage: dict, peak: bool = False) -> float:
    hit = usage.get("prompt_cache_hit_tokens", 0)
    miss = usage["prompt_tokens"] - hit
    dollars = hit * PRICE["cache_hit"] + miss * PRICE["cache_miss"]
    dollars += usage["completion_tokens"] * PRICE["output"]
    return dollars * (2 if peak else 1) / 1e6


class LLM:
    """``live`` when DEEPSEEK_API_KEY is set, otherwise offline replay.

    ``group`` names the recording file. ``repeat`` keeps repeated runs apart.
    """

    def __init__(self, group: str, directory: Path = RECORDINGS, live: bool | None = None):
        self.key = os.environ.get("DEEPSEEK_API_KEY", "")
        self.live = bool(self.key) if live is None else live
        self.path = directory / f"{group}.jsonl"
        self.saved, self.lock = {}, threading.Lock()
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                row = json.loads(line)
                self.saved[row["request"]] = row
        self.http = httpx.Client(timeout=120) if self.live else None

    def chat(self, messages: list, tools: list | None = None, max_tokens: int = 800,
             repeat: int = 0) -> dict:
        body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens,
                "temperature": 0, "thinking": {"type": "disabled"}}
        if tools:
            body["tools"] = tools
        blob = json.dumps([body, repeat], sort_keys=True).encode()
        request = hashlib.sha256(blob).hexdigest()[:20]
        if request in self.saved:
            return self.saved[request]
        if not self.live:
            raise NotRecordedError(f"{self.path}: no recording for this request; set DEEPSEEK_API_KEY")
        row = {"request": request, **self._send(body)}
        with self.lock:
            self.saved[request] = row
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(row) + "\n")
        return row

    def _send(self, body: dict) -> dict:
        for attempt in range(5):
            start = time.perf_counter()
            r = self.http.post(URL, json=body, headers={"Authorization": f"Bearer {self.key}"})
            latency = (time.perf_counter() - start) * 1000
            if r.status_code not in (429, 500, 503):
                break
            time.sleep(2**attempt)
        r.raise_for_status()
        data = r.json()
        choice, usage = data["choices"][0], data["usage"]
        return {
            "model": data["model"],
            "message": choice["message"],
            "finish_reason": choice["finish_reason"],
            "usage": usage,
            "cost_usd": cost_usd(usage, is_peak(datetime.now(UTC))),
            "latency_ms": latency,
        }
