from langchain_community.document_loaders import PyPDFLoader, TextLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from groq import Groq
import ollama
import os
from dotenv import load_dotenv
load_dotenv()

apikey = os.getenv("API_KEY")


# Load documents
def load_documents(uploaded_file=None, url=None):
    docs = []

    if uploaded_file:
        os.makedirs("data", exist_ok=True)
        if uploaded_file.name.endswith(".pdf"):
            with open("data/tempfile.pdf", "wb") as f:
                f.write(uploaded_file.read())
            loader = PyPDFLoader("data/tempfile.pdf")

        elif uploaded_file.name.endswith(".txt"):
            with open("data/tempText.txt", "wb") as f:
                f.write(uploaded_file.read())
            loader = TextLoader("data/tempText.txt")

        docs.extend(loader.load())

    if url:
        loader = WebBaseLoader(url)
        docs.extend(loader.load())

    return docs


# Chunking
def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=50
    )
    return splitter.split_documents(documents)


# Vector DB
def create_vector_db(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    db = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory="./chroma_db"
    )

    return db


# Retrieval
def retriever_search(query, vector_db, top_k=3):
    retriever = vector_db.as_retriever(
        search_type="mmr",
        search_kwargs={"k": top_k}
    )
    return retriever.invoke(query)


def generate_answer(query, retrieved_docs, chat_history, api_key):

    context = "\n".join([doc.page_content for doc in retrieved_docs])

    # Format chat history
    history_text = ""
    for msg in chat_history[-5:]:   # last 5 messages only
        role = "User" if msg["role"] == "user" else "Assistant"
        history_text += f"{role}: {msg['content']}\n"

    client = Groq(api_key=api_key)

    prompt = f"""
    You are a customer support assistant.

    Use ONLY the provided context.
    Also consider previous conversation.

    Chat History:
    {history_text}

    Context:
    {context}

    Question:
    {query}
    """

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content




def evaluate_with_llm(query, answer, contexts):

    context_text = "\n".join(contexts)

    prompt = f"""
    You are an evaluator.

    Evaluate the following:

    Question: {query}
    Answer: {answer}
    Context: {context_text}

    Give score between 0 to 1 like 0.0 to 1.0 for each of the following:
    1. Relevance (Does answer match question?)
    2. Faithfulness (Is answer grounded in context?)
    3. Context Precision (How much of the context is relevant to the answer?)

    Output format:
    Relevance: Score for relevance (0.0 to 1.0)
    Faithfulness: score for faithfulness (0.0 to 1.0)
    Context Precision: score for Context Precision (0.0 to 1.0)
    """

    response = ollama.chat(
        model="llama2:7b",
        messages=[{"role": "user", "content": prompt}]
    )

    return response['message']['content']