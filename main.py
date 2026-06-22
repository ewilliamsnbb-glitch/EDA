import pandas as pd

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

    analysis = run_analysis(df, dataset_name="CMA customer sample")

    # Print the full analysis as formatted JSON
    print(analysis.model_dump_json(indent=2))

    # Demonstrate direct field access — no JSON parsing needed
    print(f"\nDataset: {analysis.dataset_name}")
    print(f"Analysed at: {analysis.analysed_at}")
    print(f"Shape: {analysis.n_rows} rows × {analysis.n_columns} columns")
    print(f"Outliers found: {sum(c.outlier_count for c in analysis.outlier_report.columns)}")
    print(f"Columns with nulls: {len(analysis.missingness_report.columns_with_nulls)}")
    print(f"Strongest correlation: {analysis.correlation_report.pairs[0].col_a} ↔ "
          f"{analysis.correlation_report.pairs[0].col_b} "
          f"(Pearson {analysis.correlation_report.pairs[0].pearson})")


if __name__ == "__main__":
    main()