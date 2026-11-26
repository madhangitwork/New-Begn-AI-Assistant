import os
from groq import Groq
import ollama


def get_ai_response(provider, messages):

    if provider == "Groq":

        client = Groq(
            api_key=os.getenv("GROQ_API_KEY")
        )

        response = client.chat.completions.create(
            model=os.getenv(
                "GROQ_MODEL",
                "openai/gpt-oss-120b"
            ),
            messages=messages
        )

        return response.choices[0].message.content

    else:

        response = ollama.chat(
            model=os.getenv(
                "OLLAMA_MODEL",
                "llama3.2"
            ),
            messages=messages
        )

        return response.message.content