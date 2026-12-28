import pandas as pd

from backend.agent import diagnose_anomaly
from backend.analysis.analyse import run_analysis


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

    print("Diagnosing anomaly: annual_spend_eur, row 10 (Kelly)...\n")
    diagnosis = diagnose_anomaly(df, analysis, "annual_spend_eur", 10)

    print(f"Column:      {diagnosis.column}")
    print(f"Row:         {diagnosis.row_index}")
    print(f"Value:       {diagnosis.value}")
    print(f"Cause:       {diagnosis.likely_cause}")
    print(f"Confidence:  {diagnosis.confidence}")
    print(f"\nExplanation:\n{diagnosis.explanation}")
    print(f"\nSupporting evidence:")
    for e in diagnosis.supporting_evidence:
        print(f"  - {e.observation}: {e.value}")


if __name__ == "__main__":
    main()
