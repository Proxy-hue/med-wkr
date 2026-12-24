import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUTPUT_DIR = DATA_DIR / "processed"

ICD_PATTERN = re.compile(r"\b([A-TV-Z]\d{2}(?:\.\d+)?)\b", re.IGNORECASE)

ICD_GROUPS = {
    "A": "infectious",
    "B": "infectious",
    "I": "cardiovascular",
    "G": "neurological",
    "S": "trauma",
    "T": "trauma",
    "F": "psychiatric",
    "J": "respiratory",
}


def classify_icd_text(value) -> tuple[str | None, str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None, "other"
    text = str(value).strip()
    if not text:
        return None, "other"
    match = ICD_PATTERN.search(text)
    if not match:
        if "covid" in text.lower():
            return "U07", "infectious"
        return None, "other"
    code = match.group(1).upper()
    prefix = code[0]
    return code, ICD_GROUPS.get(prefix, "other")


def build_daily_by_icd(use_icd_features: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    if use_icd_features:
        raise ValueError("MVP explicitly forbids ICD features in model training")

    frames = []
    for path in sorted(DATA_DIR.glob("calls_*.xlsx")):
        frame = pd.read_excel(path)
        date_values = pd.to_datetime(frame.iloc[:, 0], errors="coerce").dt.normalize()
        diagnosis = frame.iloc[:, 8]
        classified = diagnosis.apply(classify_icd_text)
        records = pd.DataFrame({
            "date": date_values,
            "icd_code": classified.apply(lambda item: item[0]),
            "disease_group": classified.apply(lambda item: item[1]),
        })
        frames.append(records)

    if not frames:
        raise FileNotFoundError("No calls_*.xlsx files found")

    source = pd.concat(frames, ignore_index=True).dropna(subset=["date"])
    source["recognized"] = source["icd_code"].notna()
    calendar = pd.date_range(source["date"].min(), source["date"].max(), freq="D")

    daily = (
        source.groupby(["date", "disease_group"])
        .size()
        .unstack(fill_value=0)
        .reindex(calendar, fill_value=0)
        .rename_axis("date")
        .reset_index()
    )
    for column in [
        "infectious", "cardiovascular", "neurological", "trauma",
        "psychiatric", "respiratory", "other",
    ]:
        if column not in daily:
            daily[column] = 0
    daily["calls_total"] = daily[
        ["infectious", "cardiovascular", "neurological", "trauma",
         "psychiatric", "respiratory", "other"]
    ].sum(axis=1)

    recognized_count = int(source["recognized"].sum())
    report = pd.DataFrame([{
        "total_records": len(source),
        "recognized_icd_records": recognized_count,
        "recognized_share": recognized_count / len(source) if len(source) else 0.0,
        "use_icd_features": use_icd_features,
    }])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_csv(OUTPUT_DIR / "daily_by_icd.csv", index=False)
    report.to_csv(OUTPUT_DIR / "icd_recognition_report.csv", index=False)
    return daily, report
