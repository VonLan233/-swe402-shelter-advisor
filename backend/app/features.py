"""Data transformation steps shared by the notebook (training) and the API (prediction).

The notebook shows every step one by one and then checks that these functions give
exactly the same result, so the model sees the same features in both places.
"""
import pandas as pd

UNIT_DAYS = {"day": 1, "week": 7, "month": 30.44, "year": 365.25}

CATEGORICAL = ["animal_type", "intake_type", "intake_condition", "sex", "sterilized",
               "breed_primary", "color_primary"]
NUMERIC = ["age_days", "is_mix", "multicolor", "has_name", "prior_intakes",
           "intake_month", "intake_dow", "intake_hour"]


def age_to_days(text):
    """'2 years' -> 730.5 days. Negative or unreadable ages become missing (NaN)."""
    parts = str(text).split()
    if len(parts) != 2 or not parts[0].lstrip("-").isdigit():
        return float("nan")
    number, unit = int(parts[0]), parts[1].rstrip("s")
    if number < 0 or unit not in UNIT_DAYS:
        return float("nan")
    return number * UNIT_DAYS[unit]


def add_features(df):
    """Attribute construction: raw intake columns -> the 15 model features."""
    out = pd.DataFrame(index=df.index)
    out["animal_type"] = df["animal_type"]
    out["intake_type"] = df["intake_type"]
    out["intake_condition"] = df["intake_condition"]
    # 'Intact Male' -> sex = Male, sterilized = Intact
    sex = df["sex_upon_intake"].fillna("Unknown")
    out["sex"] = sex.str.extract(r"(Male|Female)", expand=False).fillna("Unknown")
    out["sterilized"] = sex.replace({"Intact Male": "Intact", "Intact Female": "Intact",
                                     "Neutered Male": "Sterilized", "Spayed Female": "Sterilized"})
    out["sterilized"] = out["sterilized"].where(out["sterilized"].isin(["Intact", "Sterilized"]), "Unknown")
    out["age_days"] = df["age_upon_intake"].map(age_to_days)
    # 'Labrador Retriever/Pit Bull' -> primary breed 'Labrador Retriever', is_mix = 1
    breed = df["breed"].astype(str)
    out["is_mix"] = breed.str.contains("Mix|/").astype(int)
    out["breed_primary"] = breed.str.split("/").str[0].str.replace(" Mix", "").str.strip()
    color = df["color"].astype(str)
    out["multicolor"] = color.str.contains("/").astype(int)
    out["color_primary"] = color.str.split("/").str[0].str.strip()
    out["has_name"] = df["name"].fillna("").astype(str).str.strip().ne("").astype(int)
    out["prior_intakes"] = df["prior_intakes"].astype(int)
    dates = pd.to_datetime(df["intake_datetime"])
    out["intake_month"] = dates.dt.month
    out["intake_dow"] = dates.dt.dayofweek
    out["intake_hour"] = dates.dt.hour
    return out[CATEGORICAL + NUMERIC]


def prepare(features, bundle):
    """Cleaning + encoding + scaling with the values learned from the training set."""
    X = features.copy()
    # class-based imputation: median age of the same animal type, then cap extreme ages
    X["age_days"] = X["age_days"].fillna(X["animal_type"].map(bundle["median_age"])).clip(upper=bundle["age_cap"])
    # rare categories -> 'Other' (lists learned from the training data)
    for col, keep in bundle["keep_values"].items():
        X[col] = X[col].where(X[col].isin(keep), "Other")
    X = pd.get_dummies(X, columns=CATEGORICAL, dtype=int)
    X = X.reindex(columns=bundle["columns"], fill_value=0)  # same columns, same order as training
    X[NUMERIC] = bundle["scaler"].transform(X[NUMERIC])
    return X
