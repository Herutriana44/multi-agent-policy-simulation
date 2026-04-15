from __future__ import annotations

import json
from typing import Any

from agents.schemas import Persona


def personas_to_json(personas: list[Persona]) -> str:
    return json.dumps(
        [p.model_dump() for p in personas],
        ensure_ascii=False,
        indent=2,
    )


def build_initial_responses_prompt(policy: str, personas: list[Persona]) -> str:
    return f"""Anda mensimulasikan respons awal masing-masing warga terhadap KEBIJAKAN berikut.
Kebijakan:
---
{policy}
---

Persona (JSON):
{personas_to_json(personas)}

Aturan:
- Setiap warga merespons sesuai persona (umur, pekerjaan, pendidikan, opini awal).
- Output HANYA JSON array tanpa markdown. Setiap elemen:
  {{"persona_id": "<id>", "ringkasan": "...", "alasan": "...", "sikap_self": "positif"|"negatif"|"netral"}}
- sikap_self adalah penilaian subjektif karakter terhadap kebijakan (bukan fakta).

Pastikan jumlah elemen sama dengan jumlah persona dan persona_id cocok.
"""


def transcript_to_text(transcript: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for turn in transcript:
        lines.append(
            f"[Ronde {turn['round']} | {turn['persona_id']}]: {turn['pesan']}"
        )
    return "\n".join(lines) if lines else "(belum ada diskusi)"


def build_round_batch_prompt(
    policy: str,
    personas: list[Persona],
    transcript: list[dict[str, Any]],
    round_no: int,
) -> str:
    return f"""Anda mensimulasikan satu ronde diskusi kelompok warga tentang kebijakan berikut.
Kebijakan:
---
{policy}
---

Persona:
{personas_to_json(personas)}

Transkrip diskusi sejauh ini:
---
{transcript_to_text(transcript)}
---

Ronde sekarang: {round_no}.
Setiap persona memberi SATU uttaran pendek (1-3 kalimat), merespons uttaran orang lain bila relevan.
Output HANYA JSON array tanpa markdown. Setiap elemen:
{{"persona_id": "<id>", "pesan": "...", "sikap_self": "positif"|"negatif"|"netral"}}
Jumlah elemen = jumlah persona, semua persona_id unik sesuai daftar.
"""


def build_round_sequential_prompt(
    policy: str,
    persona: Persona,
    other_personas_summary: str,
    transcript: list[dict[str, Any]],
    round_no: int,
) -> str:
    return f"""Anda adalah satu warga dengan persona berikut (warga ini saja yang berbicara sekarang).
Persona (JSON):
{json.dumps(persona.model_dump(), ensure_ascii=False)}

Konteks: ada warga lain dalam diskusi: {other_personas_summary}

Kebijakan:
---
{policy}
---

Transkrip diskusi:
---
{transcript_to_text(transcript)}
---

Ronde: {round_no}. Berikan SATU uttaran sebagai warga ini.
Output HANYA JSON object tanpa markdown:
{{"persona_id": "{persona.id}", "pesan": "...", "sikap_self": "positif"|"negatif"|"netral"}}
"""
