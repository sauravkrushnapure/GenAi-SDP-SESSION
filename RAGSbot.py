import streamlit as st
import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
from langchain_community.llms import Ollama

# Step 1 - Page configuration
st.set_page_config(page_title="C++ RAG ChatBot", layout="wide")
st.title("☁️ C++ RAG ChatBot using Ollama")

# Step 2 - Load environment variables
load_dotenv()

# Step 3 - Main RAG Pipeline
@st.cache_resource
def load_vectorstore():
    # Load document
    loader = TextLoader("C++_Introduction.txt", encoding="utf-8")
    documents = loader.load()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )
    final_docs = text_splitter.split_documents(documents)

    # Create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Create FAISS vector store
    db = FAISS.from_documents(final_docs, embeddings)
    return db


# Load vector store
db = load_vectorstore()

# Load LLM (Ollama)
llm = Ollama(model="gemma2:2b")

# Chat Interface
user_question = st.text_input("Ask a question about C++:")

if user_question:
    with st.spinner("Thinking..."):
        docs = db.similarity_search(user_question, k=3)

        # Combine retrieved documents into context
        context = "\n".join([doc.page_content for doc in docs])

        # Prompt
        prompt = f"""
You are a helpful assistant. 
Answer the question using ONLY the context below.

Context:
{context}

Question:
{user_question}

Answer:
"""

        response = llm.invoke(prompt)
    st.subheader("Answer:")
    st.write(response)
