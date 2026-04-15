from __future__ import annotations

import secrets
import string
from pydantic import TypeAdapter

from agents.schemas import Persona
from services.gemini_client import GeminiClient


def _random_id() -> str:
    alphabet = string.ascii_lowercase + string.digits
    return "p_" + "".join(secrets.choice(alphabet) for _ in range(10))


PERSONA_JSON_INSTRUCTIONS = """
Anda membuat daftar persona warga Indonesia yang realistis dan beragam untuk simulasi respons kebijakan.
Output HANYA JSON array (tanpa markdown), setiap elemen punya field:
"id" (string unik alfanumerik pendek),
"umur" (integer 18-75),
"pekerjaan" (string),
"opini_awal" (string singkat 1-2 kalimat tentang isu sosial ekonomi umum, belum tentang kebijakan spesifik),
"tingkat_pendidikan" (string, mis. SD, SMP, SMA, D3, S1, S2).

Variasikan pekerjaan, pendidikan, dan opini. Bahasa Indonesia.
"""


def generate_personas(
    client: GeminiClient,
    n_agents: int,
    *,
    seed_note: str = "",
    acquire_tag: str = "personas",
) -> list[Persona]:
    if n_agents < 1:
        raise ValueError("n_agents must be >= 1")
    prompt = f"""{PERSONA_JSON_INSTRUCTIONS}
Jumlah persona: {n_agents}.
{('Catatan seed/run: ' + seed_note) if seed_note else ''}
"""
    parsed, _raw = client.generate_json(
        prompt,
        acquire_reason=f"{acquire_tag}:persona_batch",
        temperature=0.9,
    )
    if not isinstance(parsed, list):
        raise ValueError("Expected JSON array of personas")
    adapter = TypeAdapter(list[Persona])
    personas: list[Persona] = adapter.validate_python(parsed)
    seen: set[str] = set()
    for p in personas:
        if p.id in seen:
            p.id = _random_id()
        seen.add(p.id)
    if len(personas) != n_agents:
        raise ValueError(f"Expected {n_agents} personas, got {len(personas)}")
    return personas
