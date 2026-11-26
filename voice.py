import os
from io import BytesIO

from groq import Groq
from gtts import gTTS


def speech_to_text(audio_bytes):

    client = Groq(
        api_key=os.getenv("GROQ_API_KEY")
    )

    result = client.audio.transcriptions.create(
        file=("recording.wav", audio_bytes),
        model="whisper-large-v3-turbo"
    )

    return result.text


def text_to_speech(text):

    audio = BytesIO()

    tts = gTTS(
        text=text,
        lang="en"
    )

    tts.write_to_fp(audio)

    return audio.getvalue()