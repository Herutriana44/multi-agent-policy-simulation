from __future__ import annotations

import json
from typing import Any, Callable

import config
from agents.schemas import SentimentLabelItem
from pydantic import TypeAdapter
from services.gemini_client import GeminiClient


def build_sentiment_batch_prompt(policy: str, items: list[dict[str, str]]) -> str:
    """items: list of {id_utterance, teks}"""
    payload = json.dumps(items, ensure_ascii=False, indent=2)
    return f"""Anda mengklasifikasikan sentimen teks terhadap KEBIJAKAN berikut (bukan sentimen umum).
Kebijakan:
---
{policy}
---

Data (JSON array id_utterance + teks):
{payload}

Untuk setiap item, pilih sentimen terhadap kebijakan: positif, negatif, atau netral.
Output HANYA JSON object dengan key "labels" berisi array:
{{"id_utterance": "...", "sentimen": "positif"|"negatif"|"netral", "keyakinan": 0.0-1.0}}
keyakinan opsional; jika tidak yakin gunakan null.
"""


def classify_sentiment_batches(
    client: GeminiClient,
    policy: str,
    utterances: list[dict[str, str]],
    *,
    batch_size: int | None = None,
    emit: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """utterances: {id_utterance, teks}"""
    bs = batch_size or config.SENTIMENT_BATCH_SIZE
    out: list[dict[str, Any]] = []
    for i in range(0, len(utterances), bs):
        chunk = utterances[i : i + bs]
        prompt = build_sentiment_batch_prompt(policy, chunk)
        parsed, _raw = client.generate_json(
            prompt,
            model=config.GEMINI_ANALYSIS_MODEL,
            acquire_reason=f"sentiment_batch:{i // bs}",
            temperature=0.1,
        )
        if isinstance(parsed, dict) and "labels" in parsed:
            labels_raw = parsed["labels"]
        elif isinstance(parsed, list):
            labels_raw = parsed
        else:
            raise ValueError("Unexpected sentiment JSON shape")
        adapter = TypeAdapter(list[SentimentLabelItem])
        labels = adapter.validate_python(labels_raw)
        for lab in labels:
            row = {
                "id_utterance": lab.id_utterance,
                "sentimen": lab.sentimen,
                "keyakinan": lab.keyakinan,
            }
            out.append(row)
        if emit:
            emit(
                {
                    "type": "analysis_update",
                    "phase": "sentiment_batch",
                    "batch_index": i // bs,
                    "count": len(labels),
                }
            )
    return out


def sentiment_distribution(labels: list[dict[str, Any]]) -> dict[str, float]:
    total = len(labels)
    if total == 0:
        return {"positif": 0.0, "negatif": 0.0, "netral": 0.0}
    counts: dict[str, int] = {"positif": 0, "negatif": 0, "netral": 0}
    for row in labels:
        s = row.get("sentimen")
        if s in counts:
            counts[str(s)] += 1
        else:
            counts["netral"] += 1
    return {k: round(100.0 * v / total, 2) for k, v in counts.items()}
