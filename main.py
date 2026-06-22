import pandas as pd

from eda import (
    categorical_summary,
    correlation_report,
    detect_outliers,
    missingness_report,
    numeric_summary,
    profile_schema,
)


def main() -> None:
    # Designed so that age and annual_spend_eur are null in the same rows
    # to produce a visible null correlation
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

    print("=== Schema profile ===")
    print(profile_schema(df).model_dump_json(indent=2))

    print("\n=== Numeric summary ===")
    print(numeric_summary(df).model_dump_json(indent=2))

    print("\n=== Categorical summary ===")
    print(categorical_summary(df).model_dump_json(indent=2))

    print("\n=== Outliers ===")
    print(detect_outliers(df).model_dump_json(indent=2))

    print("\n=== Correlations ===")
    print(correlation_report(df).model_dump_json(indent=2))

    print("\n=== Missingness ===")
    print(missingness_report(df).model_dump_json(indent=2))


if __name__ == "__main__":
    main()