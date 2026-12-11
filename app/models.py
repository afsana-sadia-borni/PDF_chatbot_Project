import base64
import binascii
import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from app import config

_DATA_URL = re.compile(r"^data:image/(png|jpeg|jpg|webp|gif);base64,([A-Za-z0-9+/=\s]+)$")


class AskRequest(BaseModel):
    question: str = Field("", description="A question about Machine Learning Essentials")
    image: Optional[str] = Field(
        None,
        description="Optional image attached to the question, as a data URL "
                    "(data:image/png|jpeg|webp|gif;base64,...). It is read by a vision model and "
                    "used to search the book; it is never cited as a source.",
    )

    @field_validator("question")
    @classmethod
    def check_question(cls, v: str) -> str:
        v = v.strip()
        if len(v) > 1000:
            raise ValueError("question is too long (max 1000 characters)")
        return v

    @field_validator("image")
    @classmethod
    def check_image(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not v.strip():
            return None
        m = _DATA_URL.match(v.strip())
        if not m:
            raise ValueError("image must be a base64 data URL of a PNG, JPEG, WebP or GIF image")
        try:
            raw = base64.b64decode(m.group(2), validate=False)
        except (binascii.Error, ValueError):
            raise ValueError("image is not valid base64")
        if len(raw) > config.MAX_IMAGE_MB * 1024 * 1024:
            raise ValueError(f"image is too large (max {config.MAX_IMAGE_MB:g} MB)")
        if len(raw) < 32:
            raise ValueError("image is empty or broken")
        return v.strip()

    @model_validator(mode="after")
    def need_something(self):
        if not self.question and not self.image:
            raise ValueError("question must not be empty")
        return self


class Source(BaseModel):
    section: str
    page: int
    type: Literal["text", "table", "figure", "formula"]
    label: str = ""


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


class AskDebugResponse(AskResponse):
    # retrieved chunks + scores, gate decision, calculations, timings, token usage, raw LLM JSON
    debug: dict
