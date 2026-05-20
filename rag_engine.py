from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from dotenv import load_dotenv

import pdfminer.high_level
import os

load_dotenv()

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_vectorstore(pdf_file) -> FAISS:

    pdf_path = pdf_file.name
    print(f"\n📄 Loading PDF from: {pdf_path}")

    text = pdfminer.high_level.extract_text(pdf_path)

    if not text.strip():
        raise ValueError("No readable text found in PDF.")

    print(f"✅ Extracted {len(text)} characters")

    docs = [Document(page_content=text, metadata={"source": pdf_path})]

    # BIGGER chunks + MORE overlap = tables stay intact
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " "]
    )

    chunks = splitter.split_documents(docs)
    print(f"✅ Created {len(chunks)} chunks")

    print("🧠 Creating embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    vectorstore = FAISS.from_documents(chunks, embeddings)
    print("✅ Vectorstore ready!")

    return vectorstore


def build_qa_chain(vectorstore: FAISS) -> RetrievalQA:

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found. Check your .env file.")
    print(f"✅ Groq API Key Loaded: {api_key[:8]}...")

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0,        # 0 = factual, no creativity
        api_key=api_key
    )

    # Better prompt — tells model to try harder before giving up
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""You are an expert assistant analyzing a document.

The document may contain tables, numbers, and mixed content.
Search carefully through ALL the context provided before answering.
If the answer is in a table or list, extract it clearly.
Only say "I don't know" if the answer is truly not present anywhere in the context.

Context:
{context}

Question:
{question}

Answer (be specific and detailed):"""
    )

    # k=6 = fetch more chunks = better chance of finding the answer
    retriever = vectorstore.as_retriever(
        search_type="mmr",           # MMR = diverse results, less repetition
        search_kwargs={
            "k": 6,
            "fetch_k": 20            # search wider, return best 6
        }
    )

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True
    )

    print("✅ QA Chain Ready!")
    return chain