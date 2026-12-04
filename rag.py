from io import BytesIO

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

import streamlit as st


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


def extract_text_from_pdf(pdf_file):

    pdf_reader = PdfReader(
        BytesIO(pdf_file)
    )

    extracted_pages = []

    for page in pdf_reader.pages:

        page_text = page.extract_text()

        if page_text:
            extracted_pages.append(page_text)

    document_text = "\n".join(extracted_pages)

    return document_text, len(pdf_reader.pages)


def split_text_into_chunks(
    text,
    chunk_size=180,
    chunk_overlap=40
):

    words = text.split()

    chunks = []

    step_size = chunk_size - chunk_overlap

    for start_index in range(
        0,
        len(words),
        step_size
    ):

        end_index = start_index + chunk_size

        chunk_words = words[
            start_index:end_index
        ]

        chunk_text = " ".join(chunk_words)

        if chunk_text.strip():
            chunks.append(chunk_text)

    return chunks


def create_chunk_embeddings(
    chunks,
    model
):

    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings.astype("float32")


def create_faiss_index(embeddings):

    embedding_dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(
        embedding_dimension
    )

    index.add(
        np.ascontiguousarray(
            embeddings,
            dtype="float32"
        )
    )

    return index


def retrieve_relevant_chunks(
    question,
    model,
    index,
    chunks,
    top_k=3
):

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    question_embedding = np.ascontiguousarray(
        question_embedding,
        dtype="float32"
    )

    actual_top_k = min(
        top_k,
        len(chunks)
    )

    scores, indices = index.search(
        question_embedding,
        actual_top_k
    )

    relevant_chunks = []

    for chunk_index in indices[0]:

        if chunk_index != -1:

            relevant_chunks.append(
                chunks[chunk_index]
            )

    return relevant_chunks
