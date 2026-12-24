from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUTPUT_DIR = DATA_DIR / "processed"

DATE_COLUMN = 0
CALL_NUMBER_COLUMN = 1
DIAGNOSIS_COLUMN = 8


def load_source_frames() -> list[pd.DataFrame]:
    frames = []
    for path in sorted(DATA_DIR.glob("calls_*.xlsx")):
        frames.append(pd.read_excel(path))
    if not frames:
        raise FileNotFoundError(f"No calls_*.xlsx files found in {DATA_DIR}")
    return frames


def build_daily_calls() -> pd.DataFrame:
    frames = load_source_frames()
    dates = pd.concat(
        [
            pd.to_datetime(frame.iloc[:, DATE_COLUMN], errors="coerce")
            .dropna()
            .dt.normalize()
            for frame in frames
        ],
        ignore_index=True,
    )
    daily_counts = dates.groupby(dates).size()
    calendar = pd.date_range(daily_counts.index.min(), daily_counts.index.max(), freq="D")
    daily = (
        daily_counts.reindex(calendar)
        .rename("calls")
        .rename_axis("date")
        .reset_index()
    )
    daily["is_missing_gap"] = (
        daily["date"].between("2020-02-05", "2020-03-02")
        & daily["calls"].isna()
    )
    daily["exclude_from_train"] = daily["is_missing_gap"] | daily["calls"].isna()
    daily["is_imputed"] = False
    return daily


def impute_missing_gap_synthetic(
    daily: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    result = daily.copy()
    result["is_imputed"] = False
    known = result.dropna(subset=["calls"])["calls"].astype(float)
    rng = np.random.default_rng(seed)
    mask = result["is_missing_gap"].fillna(False)
    imputed = rng.normal(loc=known.mean(), scale=known.std(), size=int(mask.sum()))
    result.loc[mask, "calls"] = np.clip(imputed, 0, None)
    result.loc[mask, "is_imputed"] = True
    result["exclude_from_train"] = result["is_missing_gap"] & ~result["is_imputed"]
    return result


def diagnose_missing_dates(daily: pd.DataFrame) -> pd.DataFrame:
    missing = daily.loc[daily["calls"].isna(), ["date"]].copy()
    missing["reason"] = "No source rows for this calendar date"
    return missing


def find_suspicious_dates(daily: pd.DataFrame) -> pd.DataFrame:
    known = daily.dropna(subset=["calls"]).copy()
    if len(known) < 30:
        return pd.DataFrame(
            columns=["date", "calls", "reason", "rolling_mean_7", "iqr_bounds"]
        )

    values = known["calls"].astype(float)
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    iqr_low = q1 - 1.5 * iqr
    iqr_high = q3 + 1.5 * iqr
    rolling_mean = values.rolling(7, center=True, min_periods=3).mean()
    previous_neighbour = values.shift(1)
    next_neighbour = values.shift(-1)
    std = values.std()

    records = []
    for position, row in known.iterrows():
        reasons = []
        calls = float(row["calls"])
        mean = rolling_mean.loc[position]
        if calls < iqr_low or calls > iqr_high:
            reasons.append("IQR outlier")
        if pd.notna(mean) and abs(calls - mean) > 2 * std:
            reasons.append("Large deviation from centered 7-day mean")
        if pd.notna(previous_neighbour.loc[position]) and pd.notna(next_neighbour.loc[position]):
            neighbour_mean = (
                previous_neighbour.loc[position] + next_neighbour.loc[position]
            ) / 2
            if abs(calls - neighbour_mean) > 2 * std:
                reasons.append("Large deviation from immediate neighbours")
        weekday_mean = known.loc[
            known["date"].dt.dayofweek == row["date"].dayofweek,
            "calls",
        ].mean()
        if abs(calls - weekday_mean) > 2 * std:
            reasons.append("Large deviation from same-weekday mean")
        if reasons:
            records.append({
                "date": row["date"],
                "calls": int(row["calls"]),
                "reason": "; ".join(reasons),
                "rolling_mean_7": None if pd.isna(mean) else round(float(mean), 2),
                "iqr_bounds": f"{iqr_low:.2f} - {iqr_high:.2f}",
            })
    return pd.DataFrame(records)


def audit_source_files() -> dict:
    frames = load_source_frames()
    file_audits = []
    combined = []

    for path, frame in zip(sorted(DATA_DIR.glob("calls_*.xlsx")), frames):
        date_values = pd.to_datetime(frame.iloc[:, DATE_COLUMN], errors="coerce")
        call_numbers = frame.iloc[:, CALL_NUMBER_COLUMN]
        diagnosis = frame.iloc[:, DIAGNOSIS_COLUMN]
        diagnosis_text = diagnosis.dropna().astype(str)
        icd_matches = diagnosis_text.str.extract(
            r"([A-TV-Z]\d{2}(?:\.\d+)?)",
            expand=False,
        ).dropna()

        file_audits.append({
            "file": path.name,
            "rows": len(frame),
            "date_min": date_values.min(),
            "date_max": date_values.max(),
            "date_nulls": int(date_values.isna().sum()),
            "exact_duplicate_rows": int(frame.duplicated().sum()),
            "duplicate_call_numbers": int(call_numbers.duplicated().sum()),
            "diagnosis_non_null": int(diagnosis.notna().sum()),
            "diagnosis_unique": int(diagnosis.nunique()),
            "icd_codes_detected": int(icd_matches.nunique()),
        })
        combined.append(pd.DataFrame({
            "date": date_values,
            "call_number": call_numbers.astype("string"),
        }).assign(file=path.name))

    combined_calls = pd.concat(combined, ignore_index=True).dropna(
        subset=["date", "call_number"]
    )
    duplicate_keys = combined_calls.duplicated(
        subset=["date", "call_number"],
        keep=False,
    )
    cross_journal_overlap_count = int(
        (
            combined_calls.loc[duplicate_keys]
            .groupby(["date", "call_number"])["file"]
            .nunique()
            > 1
        ).sum()
    )

    daily = build_daily_calls()
    missing = diagnose_missing_dates(daily)
    suspicious = find_suspicious_dates(daily)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_csv(OUTPUT_DIR / "daily_calls.csv", index=False)
    missing.to_csv(OUTPUT_DIR / "missing_dates.csv", index=False)
    suspicious.to_csv(OUTPUT_DIR / "suspicious_dates.csv", index=False)
    pd.DataFrame(file_audits).to_csv(OUTPUT_DIR / "source_audit.csv", index=False)

    monthly = (
        daily.assign(
            year=daily["date"].dt.year,
            month=daily["date"].dt.month,
        )
        .groupby(["year", "month"])
        .agg(
            calendar_days=("date", "size"),
            known_days=("calls", lambda values: values.notna().sum()),
            missing_days=("calls", lambda values: values.isna().sum()),
            calls=("calls", "sum"),
        )
        .reset_index()
    )
    monthly.to_csv(OUTPUT_DIR / "monthly_completeness.csv", index=False)

    return {
        "files": file_audits,
        "cross_journal_overlap_count": cross_journal_overlap_count,
        "daily_rows": len(daily),
        "known_daily_rows": int(daily["calls"].notna().sum()),
        "missing_dates": len(missing),
        "suspicious_dates": len(suspicious),
        "monthly": monthly,
    }


def print_audit_report(audit: dict) -> None:
    print("Source audit")
    for item in audit["files"]:
        print(
            f"- {item['file']}: {item['rows']} rows, "
            f"{item['date_min']} — {item['date_max']}, "
            f"{item['exact_duplicate_rows']} exact duplicates, "
            f"{item['duplicate_call_numbers']} duplicate call numbers"
        )
    print(f"Cross-journal date+call overlaps: {audit['cross_journal_overlap_count']}")
    print(
        f"Calendar: {audit['daily_rows']} days, "
        f"{audit['known_daily_rows']} known, "
        f"{audit['missing_dates']} missing"
    )
    print(f"Suspicious dates: {audit['suspicious_dates']}")
    print("\nMonthly completeness")
    print(audit["monthly"].to_string(index=False))
