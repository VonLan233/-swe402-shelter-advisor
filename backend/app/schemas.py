from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class AnimalProfile(BaseModel):
    """Information known when an animal arrives at the shelter."""
    animal_type: Literal["Dog", "Cat"]
    intake_type: str = Field(description="Stray, Owner Surrender, Public Assist or Abandoned", examples=["Stray"])
    intake_condition: str = Field(description="e.g. Normal, Injured, Sick, Nursing, Neonatal, Aged", examples=["Normal"])
    sex_upon_intake: str = Field(description="Intact Male, Intact Female, Neutered Male, Spayed Female or Unknown",
                                 examples=["Intact Male"])
    age_upon_intake: str = Field(pattern=r"^\d+ (day|week|month|year)s?$", description="e.g. '3 years', '6 weeks'",
                                 examples=["3 years"])
    breed: str = Field(examples=["Pit Bull Mix"])
    color: str = Field(examples=["Brown/White"])
    name: str = Field("", description="Empty string if the animal has no name")
    prior_intakes: int = Field(0, ge=0, description="Number of earlier stays at the shelter")
    intake_datetime: str | None = Field(None, description="ISO datetime, e.g. 2024-12-05T10:00:00; defaults to now",
                                        examples=["2024-12-05T10:00:00"])

    # Reject an invalid date here (HTTP 422) instead of failing later in the feature code
    @field_validator("intake_datetime")
    @classmethod
    def check_datetime(cls, value):
        if not value:
            return None
        try:
            return datetime.fromisoformat(value).isoformat()
        except ValueError:
            raise ValueError("intake_datetime must be an ISO datetime, e.g. 2024-12-05T10:00:00") from None


class Prediction(BaseModel):
    adoption_probability: float
    likelihood: Literal["high", "moderate", "low"]
    predicted_outcome: str
    engineered_features: dict
    model: str


class AskRequest(BaseModel):
    question: str = Field(min_length=3, examples=["How should neonatal kittens be cared for in foster homes?"])
    k: int = Field(5, ge=1, le=10)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AgentRequest(BaseModel):
    message: str = Field(min_length=1, examples=["A 3-year-old stray intact male pit bull mix, brown/white, "
                                                 "normal condition, no name, first visit. Make an adoption plan."])
    history: list[ChatTurn] = []
