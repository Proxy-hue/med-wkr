from pathlib import Path
from datetime import date, datetime
import sys

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from data.merge_call_journals import read_journal
from src.data_audit import build_daily_calls, find_suspicious_dates

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_DIR = DATA_DIR / "DataLists"
OUTPUT_DIR = DATA_DIR / "processed"
OUTPUT_FILE = OUTPUT_DIR / "suspicious_dates_audit.xlsx"


def format_excel_sheet(workbook, sheet_name: str) -> None:
    sheet = workbook[sheet_name]
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="4F81BD")
    for column_cells in sheet.columns:
        width = 12
        for cell in column_cells:
            if cell.value is not None:
                width = max(width, min(len(str(cell.value)) + 2, 55))
        sheet.column_dimensions[get_column_letter(column_cells[0].column)].width = width


def load_raw_counts() -> tuple[dict[pd.Timestamp, int], dict[pd.Timestamp, list[dict]]]:
    count_by_date = {}
    calls_by_date = {}

    for path in sorted(RAW_DIR.glob("*.xls")):
        calls = read_journal(str(path))
        for call in calls:
            call_date = call.get("Дата")
            if not isinstance(call_date, (pd.Timestamp, datetime, date)):
                continue
            normalized_date = pd.Timestamp(call_date).normalize()
            count_by_date[normalized_date] = count_by_date.get(normalized_date, 0) + 1
            calls_by_date.setdefault(normalized_date, []).append(call)

    return count_by_date, calls_by_date


def raw_check_status(daily_calls: int, raw_calls: int | None) -> str:
    if raw_calls is None:
        return "No matching rows found in original XLS journals"
    if daily_calls == raw_calls:
        return f"Matched original XLS parser ({raw_calls} rows)"
    return f"Mismatch: daily table={daily_calls}, original parser={raw_calls}"


def preliminary_status(date: pd.Timestamp, calls: float, reason: str, raw_status: str) -> str:
    if "Mismatch" in raw_status:
        return "Вероятная ошибка данных или парсера"
    if date == pd.Timestamp("2022-01-31"):
        return "Возможная неполная регистрация"
    if date == pd.Timestamp("2020-03-21"):
        return "Статистически необычное или неполная регистрация"
    if pd.Timestamp("2020-01-01") <= date <= pd.Timestamp("2020-01-20"):
        return "Статистически необычное; причина не установлена"
    if date in (pd.Timestamp("2022-01-30"), pd.Timestamp("2022-02-01")):
        return "Статистически необычное"
    if "IQR outlier" in reason:
        return "Статистически необычное"
    if "same-weekday" in reason or "week" in reason:
        return "Статистически необычное"
    return "Причина не установлена"


def build_suspicious_summary(daily: pd.DataFrame) -> pd.DataFrame:
    suspicious = find_suspicious_dates(daily)
    raw_counts, _ = load_raw_counts()

    known = daily.dropna(subset=["calls"]).copy()
    values = known["calls"].astype(float)
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    iqr_low = q1 - 1.5 * iqr
    iqr_high = q3 + 1.5 * iqr
    rolling_mean = values.rolling(7, center=True, min_periods=3).mean()
    std = values.std()

    records = []
    for suspicious_row in suspicious.itertuples(index=False):
        date = pd.Timestamp(suspicious_row.date)
        calls = float(suspicious_row.calls)
        before = daily[daily["date"].between(date - pd.Timedelta(days=7), date - pd.Timedelta(days=1))]
        after = daily[daily["date"].between(date + pd.Timedelta(days=1), date + pd.Timedelta(days=7))]

        before_values = {}
        for offset in range(7, 0, -1):
            day = date - pd.Timedelta(days=offset)
            row = daily[daily["date"] == day]
            before_values[f"calls_-{offset}"] = None if row.empty or pd.isna(row.iloc[0]["calls"]) else float(row.iloc[0]["calls"])

        after_values = {}
        for offset in range(1, 8):
            day = date + pd.Timedelta(days=offset)
            row = daily[daily["date"] == day]
            after_values[f"calls_+{offset}"] = None if row.empty or pd.isna(row.iloc[0]["calls"]) else float(row.iloc[0]["calls"])

        previous_7 = (
            daily[daily["date"].between(date - pd.Timedelta(days=7), date - pd.Timedelta(days=1))]["calls"]
            .dropna()
            .tail(7)
        )
        previous_7_mean = previous_7.mean() if len(previous_7) else None

        weekday_mean = known.loc[
            known["date"].dt.dayofweek == date.dayofweek, "calls"
        ].mean()

        position_matches = known.index[known["date"] == date]
        centered_mean = None
        if len(position_matches):
            position = position_matches[0]
            centered_mean = rolling_mean.loc[position]

        raw_count = raw_counts.get(date)
        raw_status = raw_check_status(calls, raw_count)

        records.append(
            {
                "date": date,
                "calls": int(calls),
                **before_values,
                **after_values,
                "previous_7_mean": None if pd.isna(previous_7_mean) else round(float(previous_7_mean), 2),
                "same_weekday_mean": round(float(weekday_mean), 2),
                "centered_7_mean": None if pd.isna(centered_mean) else round(float(centered_mean), 2),
                "iqr_low": round(float(iqr_low), 2),
                "iqr_high": round(float(iqr_high), 2),
                "reason": suspicious_row.reason,
                "raw_source_check": raw_status,
                "preliminary_status": preliminary_status(
                    date, calls, suspicious_row.reason, raw_status
                ),
            }
        )

    return pd.DataFrame(records)


def build_period_sheets(daily: pd.DataFrame) -> dict[str, pd.DataFrame]:
    january = daily[daily["date"].dt.year.eq(2020) & daily["date"].dt.month.eq(1)].copy()
    january_1_20 = january[january["date"].dt.day.between(1, 20)].copy()

    march_start = pd.Timestamp("2020-03-07")
    march_end = pd.Timestamp("2020-04-04")
    march_window = daily[daily["date"].between(march_start, march_end)].copy()

    feb_start = pd.Timestamp("2022-01-22")
    feb_end = pd.Timestamp("2022-02-10")
    feb_window = daily[daily["date"].between(feb_start, feb_end)].copy()

    return {
        "January2020": january,
        "January2020_1-20": january_1_20,
        "March2020_window": march_window,
        "JanFeb2022_window": feb_window,
    }


def build_algorithm_sheet(daily: pd.DataFrame) -> pd.DataFrame:
    known = daily.dropna(subset=["calls"])["calls"].astype(float)
    q1 = known.quantile(0.25)
    q3 = known.quantile(0.75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr

    return pd.DataFrame(
        [
            ["Источник данных", "Все 848 известных суточных значений за 2020–2022 годы"],
            ["IQR Q1", q1],
            ["IQR Q3", q3],
            ["IQR", iqr],
            ["IQR нижняя граница", low],
            ["IQR верхняя граница", high],
            ["IQR formula", "calls < Q1 - 1.5*IQR или calls > Q3 + 1.5*IQR"],
            ["Centered rolling mean", "values.rolling(7, center=True, min_periods=3)"],
            ["Rolling mean neighbors", "Для известного ряда — до 3 и после 3 наблюдений; пропущенные даты исключаются из известного ряда"],
            ["Rolling deviation", "abs(calls - centered_mean) > 2 * sample_std"],
            ["Immediate neighbors", "Предыдущее известное наблюдение и следующее известное наблюдение"],
            ["Neighbor deviation", "abs(calls - (previous + next)/2) > 2 * sample_std"],
            ["Same weekday mean", "Среднее всех известных значений с тем же dayofweek во всех известных годах"],
            ["Same weekday deviation", "abs(calls - weekday_mean) > 2 * sample_std"],
            ["Standard deviation", f"pandas Series.std(), ddof=1, по всем известным значениям = {known.std():.2f}"],
            ["Important limitation", "Centering and same-weekday criteria use current and future known observations; they are audit criteria, not forecasting features"],
        ],
        columns=["Parameter", "Value"],
    )


def build_raw_period_details(
    raw_calls_by_date: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    march_rows = []
    january_rows = []
    janfeb_rows = []

    period_dates = [
        pd.Timestamp("2022-01-29"),
        pd.Timestamp("2022-01-30"),
        pd.Timestamp("2022-01-31"),
        pd.Timestamp("2022-02-01"),
        pd.Timestamp("2022-02-02"),
        pd.Timestamp("2022-02-03"),
    ]
    for date in period_dates:
        for call in raw_calls_by_date.get(date, []):
            janfeb_rows.append(
                {
                    "date": date,
                    "call_number": call.get("Номер вызова"),
                    "diagnosis": call.get("Диагноз"),
                    "acceptance_time": call.get("Время принятия"),
                    "arrival_time": call.get("Время приезда"),
                    "substation": call.get("Подстанция"),
                }
            )

    march_dates = pd.date_range("2020-03-07", "2020-04-04", freq="D")
    for date in march_dates:
        for call in raw_calls_by_date.get(date, []):
            march_rows.append(
                {
                    "date": date,
                    "call_number": call.get("Номер вызова"),
                    "diagnosis": call.get("Диагноз"),
                    "acceptance_time": call.get("Время принятия"),
                    "arrival_time": call.get("Время приезда"),
                }
            )

    january_dates = pd.date_range("2020-01-01", "2020-01-20", freq="D")
    for date in january_dates:
        for call in raw_calls_by_date.get(date, []):
            january_rows.append(
                {
                    "date": date,
                    "call_number": call.get("Номер вызова"),
                    "diagnosis": call.get("Диагноз"),
                    "acceptance_time": call.get("Время принятия"),
                    "arrival_time": call.get("Время приезда"),
                }
            )

    return (
        pd.DataFrame(janfeb_rows),
        pd.DataFrame(march_rows),
        pd.DataFrame(january_rows),
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    daily = build_daily_calls()
    summary = build_suspicious_summary(daily)
    period_sheets = build_period_sheets(daily)
    algorithm = build_algorithm_sheet(daily)

    _, raw_calls_by_date = load_raw_counts()
    janfeb_raw, march_raw, january_raw = build_raw_period_details(raw_calls_by_date)

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="SuspiciousSummary", index=False)
        algorithm.to_excel(writer, sheet_name="Algorithm", index=False)
        for sheet_name, frame in period_sheets.items():
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
        janfeb_raw.to_excel(writer, sheet_name="RawJanFeb2022", index=False)
        march_raw.to_excel(writer, sheet_name="RawMarch2020", index=False)
        january_raw.to_excel(writer, sheet_name="RawJanuary2020", index=False)

    workbook = load_workbook(OUTPUT_FILE)
    for sheet_name in workbook.sheetnames:
        format_excel_sheet(workbook, sheet_name)
    workbook.save(OUTPUT_FILE)

    print(f"Created: {OUTPUT_FILE}")
    print(f"Suspicious dates: {len(summary)}")
    print(summary[["date", "calls", "preliminary_status"]].to_string(index=False))


if __name__ == "__main__":
    main()
