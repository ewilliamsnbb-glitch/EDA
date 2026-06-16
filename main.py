import pandas as pd

from eda import numeric_summary, profile_schema


def main() -> None:
    df = pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4, 5],
            "name": ["Alice", "Bob", "Charlie", None, "Eve"],
            "age": [30, 45, None, 28, 52],
            "city": ["Madrid", "Madrid", "Barcelona", "Madrid", "Valencia"],
            "annual_spend_eur": [1200.50, 2300.00, 850.75, 1100.00, 3450.20],
        }
    )

    print("=== Schema profile ===")
    profile = profile_schema(df)
    print(profile.model_dump_json(indent=2))

    print("\n=== Numeric summary ===")
    numerics = numeric_summary(df)
    print(numerics.model_dump_json(indent=2))


if __name__ == "__main__":
    main()