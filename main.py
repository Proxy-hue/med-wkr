from src.forecasting import prepare_series, evaluate
from src.data_audit import audit_source_files, print_audit_report
from src.icd_classification import build_daily_by_icd


def main():
    print_audit_report(audit_source_files())
    icd_daily, icd_report = build_daily_by_icd(use_icd_features=False)
    print("\nICD preparation")
    print(icd_report.to_string(index=False))

    daily = prepare_series(synthetic_imputation=False)
    print(
        f"Период: {daily['date'].min().date()} — "
        f"{daily['date'].max().date()}, дней: {len(daily)}"
    )

    metrics, forecasts, summary = evaluate(daily)
    print("\nSplit")
    print(
        f"Train: {summary['train_start'].date()} — {summary['train_end'].date()}, "
        f"{summary['train_days']} known days"
    )
    print(
        f"Test: {summary['test_start'].date()} — {summary['test_end'].date()}, "
        f"{summary['test_days']} available 2022 days"
    )
    print("ICD features enabled: False")
    print("\nWalk-forward, прогноз на 1 день:")
    print(metrics.to_string(index=False))
    print(f"\nПроверено прогнозов: {forecasts['date'].nunique()}")


if __name__ == "__main__":
    main()
