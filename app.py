import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.forecasting import evaluate, prepare_series


st.set_page_config(page_title="Прогноз вызовов", layout="wide")
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] { background-color: #f8fafc; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMetric"] { background: white; border: 1px solid #e2e8f0; border-radius: 10px; }
    .block-container { padding-top: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def cached_evaluate(daily: pd.DataFrame):
    return evaluate(daily)


st.title("Прогноз вызовов")

synthetic_imputation = st.sidebar.toggle(
    "Синтетика 02–03.2020",
    value=False,
)
model_name = st.selectbox(
    "Модель",
    ["Random Forest", "Seasonal Naive", "SARIMA"],
    index=0,
)

try:
    daily = prepare_series(synthetic_imputation=synthetic_imputation)
    metrics, predictions, summary = cached_evaluate(daily)
except Exception as error:
    st.error(str(error))
    st.stop()

test_chart = predictions.set_index("date")[["actual", model_name]].rename(
    columns={"actual": "Факт", model_name: "Прогноз"}
)

st.line_chart(
    test_chart,
    use_container_width=True,
    height=420,
    color=["#94a3b8", "#2563eb"],
)

st.dataframe(
    metrics.sort_values("MAE"),
    use_container_width=True,
    hide_index=True,
)

historical = daily.dropna(subset=["calls"]).set_index("date")[["calls"]].rename(
    columns={"calls": "История"}
)
st.line_chart(
    historical,
    use_container_width=True,
    height=260,
    color=["#64748b"],
)
