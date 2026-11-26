import streamlit as st
import os
import base64
import hashlib

from dotenv import load_dotenv
from chatbot import get_ai_response
from voice import speech_to_text, text_to_speech

load_dotenv()

# PAGE CONFIG
st.set_page_config(
    page_title="New Begn AI Assistant",
    page_icon="🤖",
    layout="wide"
)

# SESSION STATE
if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_audio_id" not in st.session_state:
    st.session_state.last_audio_id = None

if "audio_version" not in st.session_state:
    st.session_state.audio_version = 0

if "last_audio_output" not in st.session_state:
    st.session_state.last_audio_output = None


# BACKGROUND IMAGE
image_path = r"C:\Users\Madhan\Downloads\project image.png"

if os.path.exists(image_path):

    with open(image_path, "rb") as image:
        image_bytes = base64.b64encode(
            image.read()
        ).decode()

    st.markdown(f"""
    <style>

    .stApp {{
        background-image:
        url("data:image/png;base64,{image_bytes}");

        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}

    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stHeader"],
    [data-testid="stBottom"] {{
        background: transparent !important;
    }}

    [data-testid="stMainBlockContainer"] {{
        max-width: 1600px;
        padding-top: 15px;
    }}

    h1, h2, h3, p, label {{
        color: white !important;
    }}

    [data-testid="stVerticalBlockBorderWrapper"] {{
        background: rgba(0, 35, 75, 0.65);
        border: 1px solid #00D9FF;
        border-radius: 20px;
        padding: 15px;
        box-shadow: 0 0 15px rgba(0, 180, 255, 0.2);
    }}

    .stButton button {{
        background: linear-gradient(
            90deg, #007BFF, #00D9FF
        );
        color: white;
        border: 1px solid #00D9FF;
        border-radius: 12px;
        font-weight: bold;
    }}

    .stTextInput input {{
        background: rgba(0, 20, 45, 0.9);
        color: white;
        border: 1px solid #00D9FF;
        border-radius: 12px;
    }}

    </style>
    """, unsafe_allow_html=True)

else:
    st.error(f"Background image not found: {image_path}")


# AI RESPONSE FUNCTION
def ask_ai(prompt):

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    try:
        with st.spinner("AI is thinking..."):

            answer = get_ai_response(
                st.session_state.provider,
                st.session_state.messages
            )

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

        if st.session_state.speak:
            with st.spinner("Generating voice..."):
                st.session_state.last_audio_output = (
                    text_to_speech(answer)
                )

        else:
            st.session_state.last_audio_output = None

    except Exception as e:
        st.error(f"AI Error: {e}")


# MAIN LAYOUT
left_space, content = st.columns([0.30, 0.70])

with content:

    # TOP RIGHT MODEL SELECTOR
    model_col, empty_col = st.columns([1, 1])

    with model_col:

        provider = st.selectbox(
            "AI Model",
            ["Groq", "Ollama"]
        )

        st.session_state.provider = provider

        st.session_state.speak = st.checkbox(
            "Speak AI responses",
            value=True
        )

    # TITLE

    # TITLE
    st.markdown("""
    <div style="text-align:center; padding:10px;">

    <h1 style="
        font-size:42px;
        font-weight:800;
        color:white;
    ">
        🤖 New Begn 
        <span style="color:#00D9FF;">
            AI Assistant
        </span>
    </h1>

    <h3 style="font-size:20px;">
        Your Intelligent AI Companion
    </h3>

    </div>
    """, unsafe_allow_html=True)        
    

    # NEW CONVERSATION
    if st.button("🗑️ New Conversation"):

        st.session_state.messages = []
        st.session_state.last_audio_id = None
        st.session_state.last_audio_output = None
        st.session_state.audio_version += 1

        st.rerun()

    # VOICE AND CHAT CARDS
    voice_col, chat_col = st.columns(2)

    # VOICE ASSISTANT
    with voice_col:

        with st.container(border=True):

            st.markdown("""
            <h2 style="text-align:center;">
                🎤 Voice Assistant
            </h2>

            <p style="text-align:center;">
                Speak your question and get instant answers
            </p>
            """, unsafe_allow_html=True)

            audio_input = st.audio_input(
                "Record your question",
                key=f"audio_{st.session_state.audio_version}"
            )

            if audio_input:

                audio_bytes = audio_input.getvalue()

                audio_id = hashlib.sha256(
                    audio_bytes
                ).hexdigest()

                if audio_id != st.session_state.last_audio_id:

                    st.session_state.last_audio_id = audio_id

                    try:
                        with st.spinner("Converting voice to text..."):

                            question = speech_to_text(audio_bytes)

                        st.success(f"You said: {question}")

                        if question.strip():

                            ask_ai(question)

                            st.session_state.audio_version += 1

                            st.rerun()

                    except Exception as e:
                        st.error(f"Voice Error: {e}")

    # CHAT ASSISTANT
    with chat_col:

        with st.container(border=True):

            st.markdown("""
            <h2 style="text-align:center;">
                💬 Chat Assistant
            </h2>

            <p style="text-align:center;">
                Type your question and chat with AI
            </p>
            """, unsafe_allow_html=True)

            with st.form("chat_form", clear_on_submit=True):

                prompt = st.text_input(
                    "Your question",
                    placeholder="Type your question here..."
                )

                send = st.form_submit_button(
                    "➤ Send",
                    use_container_width=True
                )

                if send and prompt.strip():

                    ask_ai(prompt)
                    st.rerun()

    # CHAT HISTORY
    st.markdown("---")

    st.markdown(
        "<h2 style='text-align:center;'>Conversation History</h2>",
        unsafe_allow_html=True
    )

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # VOICE RESPONSE
    if st.session_state.last_audio_output:

        st.audio(
            st.session_state.last_audio_output,
            format="audio/mp3"
        )