from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class Persona(BaseModel):
    id: str
    umur: int = Field(ge=0, le=120)
    pekerjaan: str
    opini_awal: str
    tingkat_pendidikan: str


Stance = Literal["positif", "negatif", "netral"]


class AgentInitialResponse(BaseModel):
    persona_id: str
    ringkasan: str
    alasan: str
    sikap_self: Optional[Stance] = None


class RoundUtterance(BaseModel):
    persona_id: str
    pesan: str
    sikap_self: Optional[Stance] = None


class SentimentLabelItem(BaseModel):
    id_utterance: str
    sentimen: Stance
    keyakinan: Optional[float] = Field(default=None, ge=0.0, le=1.0)
