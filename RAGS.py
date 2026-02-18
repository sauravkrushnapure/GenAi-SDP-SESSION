import streamlit as st
import os
from dotenv import load_dotenv

# langchain imports
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# STEP 1: Page configuration 
# FIX: It should be 'st.set_page_config', not 'set.set_page_config'
st.set_page_config(page_title="C++ RAG ChatBot", page_icon="🗨️")
st.title("🗨️ C++ RAG ChatBot")
st.write("Ask questions about C++ programming")

# STEP 2: load environment variables
load_dotenv()

# STEP 3: Use the cache to load and process documents
@st.cache_resource
def load_vectorstore():
    # load documents
    # Ensure "C++_Introduction.txt" is in the same folder as this script
    loader = TextLoader("C++_Introduction.txt", encoding="utf-8")
    documents = loader.load()

    # FIX: Variable name was 'text_splitters' (plural) but used as 'text_splitter' (singular)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    final_docs = text_splitter.split_documents(documents)

    # create embeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # create FAISS vectorstore
    db = FAISS.from_documents(final_docs, embeddings)
    return db

# STEP 4: load vector db
# FIX: These lines must be outside (un-indented) the function to actually run
db = load_vectorstore()

# STEP 5: user input
query = st.text_input("Ask a question about C++ programming")

if query:
    # Find the top 3 most similar chunks from FAISS
    docs = db.similarity_search(query, k=3)
    st.subheader("Retrieved context: 📒")
    for i, doc in enumerate(docs):
        st.markdown(f"**Result {i+1}:**")
        st.write(doc.page_content)
        st.divider() # Added for better visual separation