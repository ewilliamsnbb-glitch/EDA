import os
from dotenv import load_dotenv
from groq import Groq


def main() -> None:
    # Read .env file into environment variables
    load_dotenv()

    # Fail fast if the key isn't set
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Check that .env exists and contains the key."
        )

    # Initialise the Groq client
    client = Groq(api_key=api_key)

    # Send a chat completion request
    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": (
                    "In two sentences: when given a new dataset for exploratory "
                    "data analysis, what are the first two things you should check?"
                ),
            }
        ],
    )

    # The response object follows OpenAI's structure: choices[0].message.content
    print(completion.choices[0].message.content)


if __name__ == "__main__":
    main()