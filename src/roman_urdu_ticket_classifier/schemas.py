"""Pydantic request schemas for the FastAPI app."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000,
                      examples=["mera order abhi tak nahi aya, 5 din ho gaye"])

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank")
        return value.strip()


class BatchClassifyRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=500)

    @field_validator("texts")
    @classmethod
    def texts_not_blank(cls, value: list[str]) -> list[str]:
        cleaned = [t.strip() for t in value]
        if any(not t for t in cleaned):
            raise ValueError("every text must not be blank")
        if any(len(t) > 4000 for t in cleaned):
            raise ValueError("each text must be at most 4000 characters")
        return cleaned
