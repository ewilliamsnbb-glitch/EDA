import pandas as pd

from eda import profile_schema


def main() -> None:
    # A small example dataset to test the schema profiler on
    df = pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4, 5],
            "name": ["Alice", "Bob", "Charlie", None, "Eve"],
            "age": [30, 45, None, 28, 52],
            "city": ["Madrid", "Madrid", "Barcelona", "Madrid", "Valencia"],
        }
    )

    profile = profile_schema(df)

    # Pydantic gives us free JSON serialisation with model_dump_json
    print(profile.model_dump_json(indent=2))


if __name__ == "__main__":
    main()