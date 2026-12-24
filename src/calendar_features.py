from pathlib import Path

import pandas as pd

try:
    import holidays
except ImportError:
    holidays = None

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
LOCAL_HOLIDAY_FILE = DATA_DIR / "processed" / "ru_holidays_2020_2022.csv"


def _fallback_calendar() -> pd.DataFrame:
    holiday_dates = [
        "2020-01-01","2020-01-02","2020-01-03","2020-01-04","2020-01-05","2020-01-06","2020-01-07","2020-01-08",
        "2020-02-24","2020-03-09","2020-05-01","2020-05-04","2020-05-05","2020-05-09","2020-05-11","2020-06-12","2020-06-24","2020-07-01","2020-11-04",
        "2021-01-01","2021-01-02","2021-01-03","2021-01-04","2021-01-05","2021-01-06","2021-01-07","2021-01-08","2021-01-09","2021-01-10",
        "2021-02-22","2021-02-23","2021-03-08","2021-05-01","2021-05-03","2021-05-10","2021-06-14","2021-11-04","2021-11-05","2021-11-06","2021-11-07",
        "2022-01-01","2022-01-02","2022-01-03","2022-01-04","2022-01-05","2022-01-06","2022-01-07","2022-01-08","2022-01-09",
        "2022-02-23","2022-03-07","2022-03-08","2022-05-02","2022-05-03","2022-05-09","2022-05-10","2022-06-13","2022-11-04",
    ]
    pre_holidays = [
        "2020-04-30","2020-05-08","2020-11-03","2020-12-31",
        "2021-02-20","2021-03-05","2021-04-30","2021-06-11","2021-11-03","2021-12-31",
        "2022-02-22","2022-03-04","2022-04-29","2022-05-06","2022-11-03","2022-12-31",
    ]
    calendar = pd.date_range("2020-01-01", "2022-12-31", freq="D")
    holiday_set = set(pd.to_datetime(holiday_dates))
    pre_set = set(pd.to_datetime(pre_holidays))
    return pd.DataFrame({
        "date": calendar,
        "is_ru_holiday": [int(date in holiday_set) for date in calendar],
        "is_pre_holiday": [int(date in pre_set) for date in calendar],
    })


def get_ru_calendar() -> pd.DataFrame:
    if holidays is not None:
        try:
            ru = holidays.Russia(years=[2020, 2021, 2022])
            dates = pd.DatetimeIndex(sorted(pd.to_datetime(list(ru.keys()))))
            holiday_dates = set(dates)
            weekend_dates = set(
                date for date in pd.date_range("2020-01-01", "2022-12-31", freq="D")
                if date in holiday_dates
            )
            pre_holidays = set()
            for date in holiday_dates:
                previous = date - pd.Timedelta(days=1)
                if previous.year in (2020, 2021, 2022):
                    pre_holidays.add(previous)
            fallback = _fallback_calendar()
            holiday_dates.update(set(fallback.loc[fallback["is_ru_holiday"] == 1, "date"]))
            pre_holidays.update(set(fallback.loc[fallback["is_pre_holiday"] == 1, "date"]))
            calendar = pd.DataFrame({"date": pd.date_range("2020-01-01", "2022-12-31", freq="D")})
            calendar["is_ru_holiday"] = calendar["date"].isin(holiday_dates).astype(int)
            calendar["is_pre_holiday"] = calendar["date"].isin(pre_holidays).astype(int)
        except Exception:
            calendar = _fallback_calendar()
    else:
        calendar = _fallback_calendar()

    LOCAL_HOLIDAY_FILE.parent.mkdir(parents=True, exist_ok=True)
    calendar.to_csv(LOCAL_HOLIDAY_FILE, index=False)
    return calendar


def add_calendar_features(daily: pd.DataFrame) -> pd.DataFrame:
    frame = daily.copy().sort_values("date").reset_index(drop=True)
    frame["day_of_week"] = frame["date"].dt.dayofweek
    frame["month"] = frame["date"].dt.month
    frame["day_of_year"] = frame["date"].dt.dayofyear
    frame["is_weekend"] = frame["day_of_week"].isin([5, 6]).astype(int)
    frame = frame.merge(get_ru_calendar(), on="date", how="left")
    frame["is_ru_holiday"] = frame["is_ru_holiday"].fillna(0).astype(int)
    frame["is_pre_holiday"] = frame["is_pre_holiday"].fillna(0).astype(int)
    return frame
