from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any


def _entropy(probs: list[float]) -> float:
    s = sum(probs)
    if s <= 0:
        return 0.0
    h = 0.0
    for p in probs:
        if p <= 0:
            continue
        q = p / s
        h -= q * math.log(q + 1e-12, 2)
    return round(h, 4)


def diversity_metrics(
    sentiment_labels: list[dict[str, Any]],
    texts: list[str],
) -> dict[str, Any]:
    labels = [str(x.get("sentimen", "netral")) for x in sentiment_labels]
    c = Counter(labels)
    total = len(labels) or 1
    probs = [c.get("positif", 0), c.get("negatif", 0), c.get("netral", 0)]
    ent = _entropy([float(x) for x in probs])
    lens = [len(t) for t in texts if t]
    avg_len = round(sum(lens) / len(lens), 2) if lens else 0.0
    toks = []
    for t in texts:
        toks.extend(re.findall(r"\w+", t.lower()))
    uniq_ratio = round(len(set(toks)) / (len(toks) or 1), 4)
    return {
        "entropy_sentiment": ent,
        "unique_sentiment_classes": len([k for k, v in c.items() if v > 0]),
        "avg_text_len": avg_len,
        "lexical_unique_ratio": uniq_ratio,
    }


def opinion_shift(
    before_by_persona: dict[str, str],
    after_by_persona: dict[str, str],
) -> list[dict[str, Any]]:
    rows = []
    all_ids = sorted(set(before_by_persona) | set(after_by_persona))
    for pid in all_ids:
        b = before_by_persona.get(pid, "netral")
        a = after_by_persona.get(pid, "netral")
        rows.append(
            {
                "persona_id": pid,
                "sentimen_sebelum": b,
                "sentimen_sesudah": a,
                "berubah": b != a,
            }
        )
    changed = sum(1 for r in rows if r["berubah"])
    return rows


def agreement_rate(labels_by_persona: dict[str, str]) -> dict[str, Any]:
    ids = list(labels_by_persona.keys())
    n = len(ids)
    if n < 2:
        return {"pairwise_agreement": 1.0, "pairs_compared": 0, "matrix": {}}
    agree = 0
    total_pairs = 0
    matrix: dict[str, dict[str, str]] = {}
    for i in range(n):
        matrix[ids[i]] = {}
        for j in range(i + 1, n):
            total_pairs += 1
            a, b = labels_by_persona[ids[i]], labels_by_persona[ids[j]]
            matrix[ids[i]][ids[j]] = "same" if a == b else "diff"
            if a == b:
                agree += 1
    return {
        "pairwise_agreement": round(agree / total_pairs, 4) if total_pairs else 1.0,
        "pairs_compared": total_pairs,
        "matrix": matrix,
    }


def estimate_requests(
    n_agents: int,
    num_rounds: int,
    mode: str,
    *,
    sentiment_units: int,
    sentiment_batch_size: int,
    include_persona_gen: bool = True,
    include_initial: bool = True,
) -> dict[str, int]:
    mode_l = mode.lower()
    sim = 0
    if include_persona_gen:
        sim += 1
    if include_initial:
        sim += 1
    if mode_l == "batch":
        sim += num_rounds
    else:
        sim += n_agents * num_rounds
    sent_batches = math.ceil(max(0, sentiment_units) / max(1, sentiment_batch_size))
    return {
        "simulation_requests": sim,
        "sentiment_requests": sent_batches,
        "total_requests": sim + sent_batches,
    }
