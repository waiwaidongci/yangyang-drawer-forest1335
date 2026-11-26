from pydantic import BaseModel, ConfigDict, Field


class CalibrationCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    segment_id: str = Field(min_length=2, max_length=32)
    confirmed_option: str = Field(pattern='^[ab]$')
    note: str = Field(min_length=2, max_length=500)


class DispatchCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    idempotency_key: str | None = Field(default=None, min_length=4, max_length=80)
