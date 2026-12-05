import os
from groq import Groq
import ollama


def get_ai_response(provider, messages):

    if not messages:
        raise ValueError("Chat messages cannot be empty.")

    try:

        # GROQ CLOUD AI
        if provider == "Groq":

            api_key = os.getenv("GROQ_API_KEY")

            if not api_key:
                raise ValueError(
                    "GROQ_API_KEY is missing. Check your .env file."
                )

            client = Groq(api_key=api_key)

            response = client.chat.completions.create(
                model=os.getenv(
                    "GROQ_MODEL",
                    "openai/gpt-oss-120b"
                ),
                messages=messages
            )

            answer = response.choices[0].message.content

        # OLLAMA LOCAL AI
        elif provider == "Ollama":

            response = ollama.chat(
                model=os.getenv(
                    "OLLAMA_MODEL",
                    "llama3.2"
                ),
                messages=messages
            )

            answer = response.message.content

        else:
            raise ValueError(
                f"Unsupported AI provider: {provider}"
            )

        if not answer or not answer.strip():
            raise ValueError("AI returned an empty response.")

        return answer.strip()

    except ValueError:
        raise

    except Exception as error:
        raise RuntimeError(
            f"{provider} AI Error: {error}"
        ) from error