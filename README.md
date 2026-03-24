# 🤖 Customer Support AI Assistant (RAG + Evaluation)

## 📌 Overview

This project is a **Customer Support AI Assistant** built using a **Retrieval-Augmented Generation (RAG)** pipeline.
It allows users to upload documents (TXT, PDF, or Web URLs) and ask questions based on the content.

The system retrieves relevant information from the documents and generates accurate, context-aware answers using an LLM.

---

## 🚀 Features

* 📁 Multi-source document ingestion

  * TXT files
  * PDF files
  * Web pages

* 🔍 Semantic Search using Vector Database

* 🧠 Context-aware responses using LLM (Groq)

* 💬 Chat interface with conversation memory

* 📊 Built-in Evaluation System:

  * Answer Relevance
  * Faithfulness
  * Context Precision

* 📄 Source transparency (view retrieved chunks)

---

## 🏗️ System Architecture

```
User Query
   ↓
Embedding (HuggingFace)
   ↓
Vector Search (ChromaDB)
   ↓
Top Relevant Chunks
   ↓
LLM (Groq - LLaMA)
   ↓
Final Answer
   ↓
Evaluation (Local LLM via Ollama)
```

---

## ⚙️ Tech Stack

* **Frontend:** Streamlit
* **Backend:** Python
* **LLM:** Groq (LLaMA 3)
* **Embeddings:** HuggingFace (`all-MiniLM-L6-v2`)
* **Vector DB:** ChromaDB
* **Evaluation:** Local LLM (Ollama)

---

## 📂 Project Structure

```
├── app.py               # Streamlit UI
├── rag_backend.py       # Core RAG pipeline
├── requirements.txt     # Dependencies
├── data/                # Temporary uploaded files
├── chroma_db/           # Vector database storage
└── README.md
```

---

## 🔧 Installation

### 1. Clone Repository

```bash
git clone <your-repo-link>
cd project-folder
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Environment Variables

Create a `.env` file:

```
API_KEY=your_groq_api_key
```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

---

## 🧠 How It Works

1. User uploads document or enters URL
2. Documents are:

   * Loaded
   * Chunked
   * Converted into embeddings
3. Stored in vector database (ChromaDB)
4. User asks question
5. System:

   * Retrieves relevant chunks
   * Sends context to LLM
   * Generates answer
6. Evaluation system scores:

   * Relevance
   * Faithfulness
   * Context precision

---

## 📊 Evaluation Strategy

Due to API constraints, evaluation is performed using a **local LLM (Ollama)**.

Metrics:

* **Relevance:** Does answer match the question?
* **Faithfulness:** Is answer grounded in context?
* **Context Precision:** Are retrieved chunks useful?

---

## ⚠️ Limitations

* Local LLM evaluation may be less accurate than GPT-based evaluation
* Performance depends on document quality and size

---

## 🔮 Future Improvements

* Use advanced evaluation frameworks like RAGAS / LangSmith
* Add streaming responses
* Deploy on cloud (Render / AWS)
* Improve UI/UX

---

## 🎯 Conclusion

This project demonstrates:

* End-to-end RAG pipeline
* LLM integration
* Evaluation system design
* Production-ready structure

---

## 👤 Author

**Vikas Parmar**

---
