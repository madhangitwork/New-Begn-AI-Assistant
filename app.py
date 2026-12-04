import os
import base64
import hashlib
from io import BytesIO

import faiss
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from chatbot import get_ai_response
from voice import speech_to_text, text_to_speech


# =========================================================
# 1. PAGE CONFIGURATION AND ENVIRONMENT
# =========================================================

st.set_page_config(
    page_title="New Begn AI Assistant",
    page_icon="🤖",
    layout="wide"
)

load_dotenv()


# =========================================================
# 2. SESSION STATE
# =========================================================

DEFAULTS = {
    "messages": [],
    "last_audio_id": None,
    "audio_version": 0,
    "last_audio_output": None,
    "provider": "Groq",
    "speak": True,
    "rag_file_hash": None,
    "rag_file_name": None,
    "rag_chunks": [],
    "rag_index": None,
    "rag_messages": [],
    "photo_file_hash": None,
    "photo_answer": None,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# 3. BACKGROUND IMAGE AND PAGE STYLE
# =========================================================
image_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "assets",
    "ai_background.png"
)

if os.path.exists(image_path):
    with open(image_path, "rb") as image_file:
        image_bytes = base64.b64encode(
            image_file.read()
        ).decode("utf-8")

    background_css = f"""
    <style>
    .stApp {{
        background-image:
            linear-gradient(
                rgba(0, 10, 30, 0.35),
                rgba(0, 10, 30, 0.35)
            ),
            url("data:image/png;base64,{image_bytes}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}

    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stHeader"] {{
        background: transparent !important;
    }}

    [data-testid="stMainBlockContainer"] {{
        max-width: 1600px;
        padding-top: 1rem;
    }}

    h1, h2, h3, p, label {{
        color: white;
    }}

    [data-testid="stVerticalBlockBorderWrapper"] {{
        background: rgba(0, 35, 75, 0.65);
        border: 1px solid rgba(0, 217, 255, 0.7);
        border-radius: 18px;
        padding: 14px;
    }}

    .stButton > button {{
        background: linear-gradient(90deg, #007BFF, #00D9FF);
        color: white;
        border: 1px solid #00D9FF;
        border-radius: 11px;
        font-weight: 600;
    }}

    .stTextInput input {{
        background: rgba(0, 20, 45, 0.9);
        color: white;
        border: 1px solid #00D9FF;
        border-radius: 10px;
    }}
    </style>
    """

    st.markdown(background_css, unsafe_allow_html=True)
else:
    st.warning(f"Background image not found: {image_path}")


# =========================================================
# 4. NORMAL CHAT ASSISTANT
# =========================================================

def ask_ai(prompt):
    """Send a text prompt to the selected Groq or Ollama provider."""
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

        if not answer:
            raise ValueError("The AI returned an empty response.")

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

        if st.session_state.speak:
            with st.spinner("Generating voice..."):
                st.session_state.last_audio_output = text_to_speech(answer)
        else:
            st.session_state.last_audio_output = None

        return answer

    except Exception as error:
        # Remove the user's message if the request failed.
        if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
            st.session_state.messages.pop()

        st.error(f"AI Error: {error}")
        return None


# =========================================================
# 5. PHOTO UPLOAD ASSISTANT (GROQ VISION)
# =========================================================

def analyze_image(image_bytes, image_type, question):
    """Analyze an uploaded image using Groq's vision model."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY was not found. Check your .env file."
        )

    if len(image_bytes) > 20 * 1024 * 1024:
        raise ValueError("Please upload an image smaller than 20 MB.")

    if image_type not in ("image/jpeg", "image/png"):
        raise ValueError("Please upload a JPG, JPEG, or PNG image.")

    encoded_image = base64.b64encode(image_bytes).decode("utf-8")
    image_data_url = f"data:{image_type};base64,{encoded_image}"

    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model="qwen/qwen3.8-27b",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": question
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_data_url
                        }
                    }
                ]
            }
        ],
        temperature=0.3,
        max_completion_tokens=1024
    )

    return response.choices[0].message.content


# =========================================================
# 6. RAG: EMBEDDING MODEL
# =========================================================

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


# =========================================================
# 7. RAG: PDF TEXT EXTRACTION
# =========================================================

def extract_text_from_pdf(pdf_bytes):
    pdf_reader = PdfReader(BytesIO(pdf_bytes))
    extracted_pages = []

    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            extracted_pages.append(page_text)

    document_text = "\n".join(extracted_pages)
    return document_text, len(pdf_reader.pages)


# =========================================================
# 8. RAG: TEXT CHUNKING
# =========================================================

def split_text_into_chunks(text, chunk_size=180, chunk_overlap=40):
    words = text.split()
    chunks = []
    step_size = chunk_size - chunk_overlap

    if step_size <= 0:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    for start_index in range(0, len(words), step_size):
        chunk_words = words[start_index:start_index + chunk_size]
        chunk_text = " ".join(chunk_words)

        if chunk_text.strip():
            chunks.append(chunk_text)

    return chunks


# =========================================================
# 9. RAG: EMBEDDINGS AND FAISS INDEX
# =========================================================

def create_chunk_embeddings(chunks, model):
    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return np.ascontiguousarray(embeddings, dtype="float32")


def create_faiss_index(embeddings):
    if embeddings is None or len(embeddings) == 0:
        raise ValueError("No text chunks were created from this PDF.")

    embedding_dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(embedding_dimension)
    index.add(embeddings)
    return index


# =========================================================
# 10. RAG: RETRIEVE RELEVANT DOCUMENT CHUNKS
# =========================================================

def retrieve_relevant_chunks(question, model, index, chunks, top_k=3):
    if not chunks:
        return []

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    question_embedding = np.ascontiguousarray(
        question_embedding,
        dtype="float32"
    )

    actual_top_k = min(top_k, len(chunks))
    scores, indices = index.search(question_embedding, actual_top_k)

    relevant_chunks = []
    for chunk_index in indices[0]:
        if chunk_index != -1:
            relevant_chunks.append(chunks[chunk_index])

    return relevant_chunks


# =========================================================
# 11. RAG: GENERATE DOCUMENT ANSWER
# =========================================================

def generate_rag_answer(question, relevant_chunks):
    if not relevant_chunks:
        return "I could not find relevant information in the document."

    context = "\n\n".join(relevant_chunks)

    rag_messages = [
        {
            "role": "system",
            "content": (
                "You are a document question-answering assistant. "
                "Answer using only the context from the uploaded document. "
                "If the answer is not in the context, say: "
                "'I could not find that information in the document.' "
                "Do not use outside knowledge. Keep the answer clear and concise."
            )
        },
        {
            "role": "user",
            "content": (
                f"Document context:\n\n{context}\n\n"
                f"Question:\n{question}"
            )
        }
    ]

    return get_ai_response(
        st.session_state.provider,
        rag_messages
    )


# =========================================================
# 12. MAIN PAGE LAYOUT
# =========================================================

left_space, content = st.columns([0.30, 0.70])

with content:

    # -----------------------------------------------------
    # MODEL SELECTOR
    # -----------------------------------------------------

    model_col, empty_col = st.columns([1, 1])

    with model_col:
        provider = st.selectbox(
            "AI Model",
            ["Groq", "Ollama"],
            key="ai_provider"
        )

        st.session_state.provider = provider

        st.session_state.speak = st.checkbox(
            "Speak AI responses",
            value=True,
            key="speak_checkbox"
        )

    # -----------------------------------------------------
    # MAIN TITLE
    # -----------------------------------------------------

    st.markdown(
        """
        <div style="text-align:center; padding:10px;">
            <h1 style="font-size:42px; font-weight:800; color:white;">
                🤖 New Begn
                <span style="color:#00D9FF;">AI Assistant</span>
            </h1>
            <h3 style="font-size:20px;">
                Your Intelligent AI Companion
            </h3>
        </div>
        """,
        unsafe_allow_html=True
    )

    # -----------------------------------------------------
    # NEW CONVERSATION
    # -----------------------------------------------------

    if st.button("🗑️ New Conversation"):
        st.session_state.messages = []
        st.session_state.last_audio_id = None
        st.session_state.last_audio_output = None
        st.session_state.audio_version += 1
        st.rerun()

    # -----------------------------------------------------
    # VOICE AND CHAT CARDS
    # -----------------------------------------------------

    voice_col, chat_col = st.columns(2)

    # VOICE ASSISTANT
    with voice_col:
        with st.container(border=True):
            st.markdown(
                """
                <h2 style="text-align:center;">🎤 Voice Assistant</h2>
                <p style="text-align:center;">
                    Speak your question and get instant answers
                </p>
                """,
                unsafe_allow_html=True
            )

            audio_input = st.audio_input(
                "Record your question",
                key=f"audio_{st.session_state.audio_version}"
            )

            if audio_input is not None:
                audio_bytes = audio_input.getvalue()
                audio_id = hashlib.sha256(audio_bytes).hexdigest()

                if audio_id != st.session_state.last_audio_id:
                    st.session_state.last_audio_id = audio_id

                    try:
                        with st.spinner("Converting voice to text..."):
                            question = speech_to_text(audio_bytes)

                        st.success(f"You said: {question}")

                        if question and question.strip():
                            answer = ask_ai(question)
                            if answer:
                                st.session_state.audio_version += 1
                                st.rerun()

                    except Exception as error:
                        st.error(f"Voice Error: {error}")

    # CHAT ASSISTANT
    with chat_col:
        with st.container(border=True):
            st.markdown(
                """
                <h2 style="text-align:center;">💬 Chat Assistant</h2>
                <p style="text-align:center;">
                    Type your question and chat with AI
                </p>
                """,
                unsafe_allow_html=True
            )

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

    # -----------------------------------------------------
    # PHOTO UPLOAD ASSISTANT
    # -----------------------------------------------------

    st.markdown("---")

    with st.container(border=True):
        st.markdown(
            """
            <h2 style="text-align:center;">📸 Photo Upload Assistant</h2>
            <p style="text-align:center;">
                Upload an image and ask questions about it.
            </p>
            """,
            unsafe_allow_html=True
        )

        uploaded_image = st.file_uploader(
            "Upload a photo",
            type=["jpg", "jpeg", "png"],
            key="photo_upload"
        )

        if uploaded_image is not None:
            image_bytes = uploaded_image.getvalue()
            image_type = uploaded_image.type

            st.image(
                image_bytes,
                caption=uploaded_image.name,
                use_container_width=True
            )

            photo_question = st.text_input(
                "Ask about this image",
                placeholder="Describe this image or ask a question...",
                key="photo_question"
            )

            if st.button(
                "🔍 Analyze Image",
                key="analyze_photo_button",
                use_container_width=True
            ):
                question = photo_question.strip() or (
                    "Describe this image in detail."
                )

                try:
                    with st.spinner("AI is analyzing your photo..."):
                        photo_answer = analyze_image(
                            image_bytes,
                            image_type,
                            question
                        )

                    st.session_state.photo_answer = photo_answer
                    st.success("Image analysis completed.")

                except Exception as error:
                    st.error(f"Photo Assistant Error: {error}")

            if st.session_state.photo_answer:
                st.markdown("### 🤖 AI Image Analysis")
                st.write(st.session_state.photo_answer)

    # -----------------------------------------------------
    # RAG DOCUMENT ASSISTANT
    # -----------------------------------------------------

    st.markdown("---")

    with st.container(border=True):
        st.markdown(
            """
            <h2 style="text-align:center;">📚 RAG Document Assistant</h2>
            <p style="text-align:center;">
                Upload a PDF and ask questions based on its content.
            </p>
            """,
            unsafe_allow_html=True
        )

        uploaded_pdf = st.file_uploader(
            "Upload PDF Document",
            type=["pdf"],
            key="rag_pdf"
        )

        # PROCESS PDF
        if uploaded_pdf is not None:
            pdf_bytes = uploaded_pdf.getvalue()
            file_hash = hashlib.sha256(pdf_bytes).hexdigest()

            if file_hash != st.session_state.rag_file_hash:
                # Clear old document data before processing a new PDF.
                st.session_state.rag_index = None
                st.session_state.rag_chunks = []
                st.session_state.rag_file_hash = None
                st.session_state.rag_file_name = None
                st.session_state.rag_messages = []

                try:
                    with st.spinner(
                        "Processing PDF and creating embeddings..."
                    ):
                        document_text, page_count = extract_text_from_pdf(
                            pdf_bytes
                        )

                        if not document_text.strip():
                            st.error(
                                "No readable text found. "
                                "Scanned PDFs need OCR processing."
                            )
                        else:
                            document_chunks = split_text_into_chunks(
                                document_text
                            )

                            embedding_model = load_embedding_model()

                            chunk_embeddings = create_chunk_embeddings(
                                document_chunks,
                                embedding_model
                            )

                            faiss_index = create_faiss_index(
                                chunk_embeddings
                            )

                            st.session_state.rag_chunks = document_chunks
                            st.session_state.rag_index = faiss_index
                            st.session_state.rag_file_hash = file_hash
                            st.session_state.rag_file_name = uploaded_pdf.name

                            st.success("PDF processed successfully!")
                            st.info(
                                f"Pages: {page_count} | "
                                f"Chunks: {len(document_chunks)}"
                            )

                except Exception as error:
                    st.error(f"Document processing error: {error}")

        # ASK QUESTIONS ABOUT THE PDF
        if st.session_state.rag_index is not None:
            st.success(
                f"Active Document: {st.session_state.rag_file_name}"
            )

            st.markdown("### Ask Questions About Your Document")

            for message in st.session_state.rag_messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

            with st.form("rag_question_form", clear_on_submit=True):
                rag_question = st.text_input(
                    "Your document question",
                    placeholder="Ask something from your PDF..."
                )

                rag_send = st.form_submit_button(
                    "📚 Ask Document",
                    use_container_width=True
                )

            if rag_send and rag_question.strip():
                st.session_state.rag_messages.append({
                    "role": "user",
                    "content": rag_question
                })

                try:
                    embedding_model = load_embedding_model()

                    with st.spinner("Searching document..."):
                        relevant_chunks = retrieve_relevant_chunks(
                            rag_question,
                            embedding_model,
                            st.session_state.rag_index,
                            st.session_state.rag_chunks,
                            top_k=3
                        )

                        answer = generate_rag_answer(
                            rag_question,
                            relevant_chunks
                        )

                    if not answer or not answer.strip():
                        raise ValueError(
                            "The model returned an empty response."
                        )

                    st.session_state.rag_messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                    st.rerun()

                except Exception as error:
                    if (
                        st.session_state.rag_messages
                        and st.session_state.rag_messages[-1]["role"] == "user"
                    ):
                        st.session_state.rag_messages.pop()

                    st.error(f"RAG Assistant Error: {error}")

    # -----------------------------------------------------
    # NORMAL CHAT HISTORY
    # -----------------------------------------------------

    st.markdown("---")
    st.markdown(
        """
        <h2 style="text-align:center;">Conversation History</h2>
        """,
        unsafe_allow_html=True
    )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # -----------------------------------------------------
    # VOICE RESPONSE
    # -----------------------------------------------------

    if st.session_state.last_audio_output:
        st.audio(
            st.session_state.last_audio_output,
            format="audio/mp3"
        )
