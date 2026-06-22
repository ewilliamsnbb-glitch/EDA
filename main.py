import pandas as pd

from agent import run_agent
from analyse import run_analysis


def main() -> None:
    df = pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            "name": [
                "Alice", "Bob", "Charlie", None, "Eve",
                "Frank", "Grace", "Henry", "Ivy", "Jack", "Kelly",
            ],
            "age": [30, 45, None, 28, 52, 39, None, 41, 33, 47, 38],
            "city": [
                "Madrid", "Madrid", "Barcelona", "Madrid", "Valencia",
                "Barcelona", "Madrid", "Valencia", "Madrid", "Barcelona",
                "Madrid",
            ],
            "annual_spend_eur": [
                1200.50, 2300.00, None, 1100.00, 3450.20,
                1800.00, None, 2200.00, 1500.00, 2700.00,
                18500.00,
            ],
            "years_as_customer": [1, 8, 2, 3, 12, 5, 1, 9, 4, 7, 15],
        }
    )

    print("Running analysis...")
    analysis = run_analysis(df, dataset_name="CMA customer sample")

    print("Running agent...\n")
    insights = run_agent(analysis)

    print(f"=== EDA Agent: {analysis.dataset_name} ===")
    print(f"Shape: {analysis.n_rows} rows × {analysis.n_columns} columns")
    print(f"Analysed at: {analysis.analysed_at}\n")

    for i, insight in enumerate(insights, 1):
        severity_marker = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(
            insight.severity, "⚪"
        )
        print(f"{i}. {severity_marker} [{insight.severity.upper()}] {insight.finding}")
        print(f"   Columns: {', '.join(insight.columns_involved)}")
        print(f"   Action: {insight.recommended_action}")
        print()


if __name__ == "__main__":
    main()

df.to_csv("test_customers.csv", index=False)