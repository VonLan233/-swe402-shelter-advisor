"""Run from backend/: python test_predict_datetime.py"""
from pydantic import ValidationError

from app.predictor import predict
from app.schemas import AnimalProfile

BASE = dict(animal_type="Dog", intake_type="Stray", intake_condition="Normal", sex_upon_intake="Intact Male",
            age_upon_intake="3 years", breed="Pit Bull Mix", color="Brown/White")

# Valid, empty and missing dates still give a prediction
for value in ("2024-12-05T06:00:00", "2024-12-05", "2024-12-05T06:00:00Z", "2024-W49-4", "", None):
    assert 0 <= predict(AnimalProfile(**BASE, intake_datetime=value).model_dump())["adoption_probability"] <= 1, value
# The README example is unchanged
assert predict(AnimalProfile(**BASE, intake_datetime="2024-12-05T06:00:00").model_dump())["adoption_probability"] == 0.3596
# Invalid dates are rejected before they reach the model
for value in ("string", "2024-13-45", "yesterday", "05/12/2024"):
    try:
        AnimalProfile(**BASE, intake_datetime=value)
    except ValidationError:
        continue
    raise AssertionError(f"accepted {value!r}")
print("ok")
