from __future__ import annotations

import hashlib
import traceback
from datetime import datetime, timezone
from typing import Any, Callable

from pydantic import TypeAdapter

import config
from agents.interaction import (
    build_initial_responses_prompt,
    build_round_batch_prompt,
    build_round_sequential_prompt,
)
from agents.persona_generator import generate_personas
from agents.schemas import AgentInitialResponse, Persona, RoundUtterance
from analysis.metrics import agreement_rate, diversity_metrics, estimate_requests, opinion_shift
from analysis.sentiment import classify_sentiment_batches, sentiment_distribution
from research.research_logger import ResearchLogger
from services.gemini_client import GeminiClient, QuotaExceededError
from services.rate_limiter import get_limiter


EmitFn = Callable[[dict[str, Any]], None]


def _policy_hash(policy: str) -> str:
    return hashlib.sha256(policy.encode("utf-8")).hexdigest()[:16]


def _emit_quota(emit: EmitFn | None) -> None:
    if not emit:
        return
    emit({"type": "quota_tick", "quota": get_limiter().snapshot()})


def run_pipeline(
    logger: ResearchLogger,
    params: dict[str, Any],
    emit: EmitFn | None = None,
) -> None:
    policy = str(params.get("policy") or "").strip()
    n_agents = int(params.get("n_agents", 5))
    num_rounds = int(params.get("num_rounds", 2))
    mode = str(params.get("mode", "batch")).lower()
    seed_note = str(params.get("seed", "") or "")
    temperature = float(params.get("temperature", 0.5))

    status = "ok"
    analysis_skipped: dict[str, Any] = {}
    manifest: dict[str, Any] = {}

    try:
        if not policy:
            raise ValueError("policy is required")
        if mode not in ("batch", "sequential"):
            raise ValueError("mode must be batch or sequential")

        client = GeminiClient()
        analysis_client = GeminiClient(model=config.GEMINI_ANALYSIS_MODEL)

        manifest = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "policy_excerpt": policy[:500],
            "policy_sha256": hashlib.sha256(policy.encode("utf-8")).hexdigest(),
            "n_agents": n_agents,
            "num_rounds": num_rounds,
            "mode": mode,
            "seed": seed_note,
            "temperature": temperature,
            "gemini_model": client.model,
            "gemini_analysis_model": analysis_client.model,
            "prompt_version": config.PROMPT_VERSION,
            "rpm_limit": config.RPM_LIMIT,
            "rpd_limit": config.RPD_LIMIT,
        }
        logger.write_manifest(manifest)
        logger.append_event("run_start", {"params": {**params, "policy": policy[:2000]}})

        if emit:
            emit({"type": "phase", "phase": "personas"})
        personas = generate_personas(
            client, n_agents, seed_note=seed_note, acquire_tag=logger.run_id
        )
        logger.write_json("personas.json", [p.model_dump() for p in personas])
        logger.append_event("personas_ready", {"count": len(personas)})
        _emit_quota(emit)
        if emit:
            emit({"type": "persona_ready", "personas": [p.model_dump() for p in personas]})

        if emit:
            emit({"type": "phase", "phase": "initial_responses"})
        init_prompt = build_initial_responses_prompt(policy, personas)
        init_parsed, _ = client.generate_json(
            init_prompt,
            acquire_reason=f"{logger.run_id}:initial",
            temperature=temperature,
        )
        if not isinstance(init_parsed, list):
            raise ValueError("initial responses: expected array")
        initial_list = TypeAdapter(list[AgentInitialResponse]).validate_python(init_parsed)
        logger.write_json(
            "initial_responses.json",
            [r.model_dump() for r in initial_list],
        )
        logger.append_event("initial_response", {"count": len(initial_list)})
        _emit_quota(emit)
        if emit:
            emit(
                {
                    "type": "initial_response",
                    "items": [r.model_dump() for r in initial_list],
                }
            )

        transcript: list[dict[str, Any]] = []
        if emit:
            emit({"type": "phase", "phase": "discussion"})

        for r in range(1, num_rounds + 1):
            if mode == "batch":
                rprompt = build_round_batch_prompt(policy, personas, transcript, r)
                rparsed, _ = client.generate_json(
                    rprompt,
                    acquire_reason=f"{logger.run_id}:round_batch:{r}",
                    temperature=temperature,
                )
                if not isinstance(rparsed, list):
                    raise ValueError(f"round {r}: expected array")
                utterances = TypeAdapter(list[RoundUtterance]).validate_python(rparsed)
                for u in utterances:
                    row = {
                        "round": r,
                        "persona_id": u.persona_id,
                        "pesan": u.pesan,
                        "sikap_self": u.sikap_self,
                    }
                    transcript.append(row)
                    if emit:
                        emit({"type": "round_message", "message": row})
            else:
                others = ", ".join(p.id for p in personas)
                for persona in personas:
                    sprompt = build_round_sequential_prompt(
                        policy, persona, others, transcript, r
                    )
                    sparsed, _ = client.generate_json(
                        sprompt,
                        acquire_reason=f"{logger.run_id}:round_seq:{r}:{persona.id}",
                        temperature=temperature,
                    )
                    if not isinstance(sparsed, dict):
                        raise ValueError(f"round {r} seq: expected object")
                    u = RoundUtterance.model_validate(sparsed)
                    row = {
                        "round": r,
                        "persona_id": u.persona_id,
                        "pesan": u.pesan,
                        "sikap_self": u.sikap_self,
                    }
                    transcript.append(row)
                    if emit:
                        emit({"type": "round_message", "message": row})
            _emit_quota(emit)
            logger.write_json("transcript.json", transcript)

        if emit:
            emit({"type": "phase", "phase": "analysis"})

        utterances_for_llm: list[dict[str, str]] = []
        for ir in initial_list:
            tid = f"initial:{ir.persona_id}"
            text = f"{ir.ringkasan}\n{ir.alasan}"
            utterances_for_llm.append({"id_utterance": tid, "teks": text})

        for row in transcript:
            tid = f"round{row['round']}:{row['persona_id']}"
            utterances_for_llm.append({"id_utterance": tid, "teks": row["pesan"]})

        sentiment_labels: list[dict[str, Any]] = []
        try:
            sentiment_labels = classify_sentiment_batches(
                analysis_client,
                policy,
                utterances_for_llm,
                emit=lambda e: emit(e) if emit else None,
            )
        except QuotaExceededError as qe:
            analysis_skipped = {"reason": "quota_exceeded", "detail": str(qe), **(qe.snapshot or {})}
            logger.append_event("analysis_partial", analysis_skipped)
            if emit:
                emit({"type": "warning", "message": "Analisis sentimen terhenti karena kuota", **analysis_skipped})

        label_map = {x["id_utterance"]: str(x.get("sentimen", "netral")) for x in sentiment_labels}

        before_by_persona: dict[str, str] = {}
        for ir in initial_list:
            tid = f"initial:{ir.persona_id}"
            before_by_persona[ir.persona_id] = label_map.get(tid, "netral")

        last_round_by_persona: dict[str, str] = {}
        for row in transcript:
            if row["round"] == num_rounds:
                tid = f"round{num_rounds}:{row['persona_id']}"
                last_round_by_persona[row["persona_id"]] = label_map.get(tid, "netral")

        shift_rows = opinion_shift(before_by_persona, last_round_by_persona)
        dist = sentiment_distribution(sentiment_labels)
        texts_for_div = [u["teks"] for u in utterances_for_llm]
        div = diversity_metrics(sentiment_labels, texts_for_div)
        agree = agreement_rate(
            {pid: last_round_by_persona.get(pid, "netral") for pid in before_by_persona}
        )

        analysis_out = {
            "sentiment_distribution_percent": dist,
            "opinion_shift": shift_rows,
            "diversity": div,
            "agreement": agree,
            "estimate_requests": estimate_requests(
                n_agents,
                num_rounds,
                mode,
                sentiment_units=len(utterances_for_llm),
                sentiment_batch_size=config.SENTIMENT_BATCH_SIZE,
            ),
            "analysis_skipped": analysis_skipped or None,
        }
        logger.write_json("analysis.json", analysis_out)
        logger.write_json("sentiment_llm_labels.json", sentiment_labels)
        logger.append_event("analysis_done", {"distribution": dist})
        _emit_quota(emit)
        if emit:
            emit({"type": "analysis_update", "analysis": analysis_out})

        quota_snap = get_limiter().snapshot()
        logger.write_json(
            "quota_usage.json",
            {"end_snapshot": quota_snap, "analysis_skipped": analysis_skipped or None},
        )

    except QuotaExceededError as e:
        status = "quota_exceeded"
        logger.append_event("error", {"error": str(e), "snapshot": e.snapshot})
        if emit:
            emit({"type": "error", "error": str(e), "quota": e.snapshot})
    except Exception as e:
        status = "error"
        logger.append_event(
            "error", {"error": str(e), "traceback": traceback.format_exc()}
        )
        if emit:
            emit({"type": "error", "error": str(e)})
    finally:
        logger.append_event("run_end", {"status": status})
        if emit:
            emit({"type": "done", "status": status})
        logger.append_runs_index(
            {
                "run_id": logger.run_id,
                "created_at": str(manifest.get("created_at", "")),
                "policy_hash": _policy_hash(policy) if policy else "",
                "n_agents": n_agents,
                "num_rounds": num_rounds,
                "mode": mode,
                "status": status,
                "gemini_model": config.GEMINI_MODEL,
            }
        )
