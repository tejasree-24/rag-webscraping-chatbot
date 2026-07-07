# 🤖 RAG Web-Scraping Chatbot

A local **Retrieval-Augmented Generation (RAG)** application that scrapes a website,
turns its content into searchable vector embeddings, and answers natural-language
questions about that content using a Groq-hosted LLM.

The project ships with **two front-ends** that share the same RAG engine:

| File      | Interface        | Run with                  |
| --------- | ---------------- | ------------------------- |
| `cli.py`  | Terminal chatbot | `python -u cli.py`        |
| `app.py`  | Streamlit web UI | `streamlit run app.py`    |

---

## 📑 Table of Contents

1. [What This Project Does](#-what-this-project-does)
2. [How RAG Works Here](#-how-rag-works-here-step-by-step)
3. [Architecture & File Layout](#-architecture--file-layout)
4. [The Tech Stack](#-the-tech-stack)
5. [Setup & Installation](#-setup--installation)
6. [Running the App](#-running-the-app)
7. [The ChromaDB → InMemoryVectorStore Migration](#-the-chromadb--inmemoryvectorstore-migration-important)
8. [Known Warnings & Gotchas](#-known-warnings--gotchas)
9. [Customizing the Project](#-customizing-the-project)
10. [Troubleshooting](#-troubleshooting)

---

## 🎯 What This Project Does

In plain terms, the app:

1. **Scrapes** a web page (default: `https://quotes.toscrape.com/`).
2. **Splits** the scraped text into overlapping chunks.
3. **Embeds** each chunk into a numeric vector using a local sentence-transformer model.
4. **Stores** those vectors in an in-memory vector database.
5. When you **ask a question**, it finds the most relevant chunks (semantic search),
   stuffs them into a prompt, and sends them to a **Groq LLM** which writes the answer.

This is the classic RAG pattern: instead of relying on what the LLM "knows," we
*retrieve* relevant context from our own data and *augment* the prompt with it, so the
model answers based on the scraped website rather than its training data.

---

## 🔄 How RAG Works Here (Step by Step)

All the logic lives in **`rag_app.py`** inside the `build_rag_chain()` function.
Here is what each stage does:

### 1. Load — Scrape the website
```python
loader = WebBaseLoader(web_paths=(url,))
docs = loader.load()
```
`WebBaseLoader` (from `langchain_community`) fetches the page and uses **BeautifulSoup**
+ **lxml** under the hood to extract the readable text into LangChain `Document` objects.

### 2. Split — Break text into chunks
```python
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = splitter.split_documents(docs)
```
LLMs and embedding models work best on smaller passages. This splits the page into
~1000-character chunks, with a 200-character **overlap** between consecutive chunks so
that a sentence split across a boundary isn't lost to either side.

### 3. Embed + Store — Turn chunks into vectors
```python
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = InMemoryVectorStore.from_documents(
    documents=splits,
    embedding=embeddings,
)
retriever = vectorstore.as_retriever()
```
- `all-MiniLM-L6-v2` is a small, fast, **local** sentence-transformer model (downloaded
  once from the Hugging Face Hub, then cached). It converts each chunk into a
  384-dimensional vector that captures its meaning.
- `InMemoryVectorStore` keeps those vectors in RAM. The `retriever` is the object that,
  given a question, returns the most semantically similar chunks.

> 💡 **Note:** The embeddings object is created **once** and reused, and the store is
> **in-memory** — there is no on-disk persistence. Every run re-scrapes and re-embeds.

### 4. Prompt — Template the instructions
```python
prompt = ChatPromptTemplate.from_template("""You are an assistant for question-answering tasks.
Use the following pieces of retrieved context to answer the question.
If you don't know the answer, just say that you don't know.
Use three sentences maximum and keep the answer concise.
Question: {question}
Context: {context}
Answer:""")
```
This tells the model to answer **only from the retrieved context**, to admit when it
doesn't know, and to stay concise. `{question}` and `{context}` are filled in at runtime.

### 5. LLM — The answer generator
```python
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
```
Uses **Groq's** ultra-fast inference of Meta's **Llama 3.3 70B**. `temperature=0` makes
answers deterministic/factual (no creative randomness). Requires a `GROQ_API_KEY`.

### 6. Chain — Wire it all together (LCEL)
```python
rag_chain = (
    {
        "context": retriever | format_documents,
        "question": RunnablePassthrough(),
    }
    | prompt
    | llm
    | StrOutputParser()
)
```
This is **LangChain Expression Language (LCEL)**. Read it left to right:
- The incoming question is sent two places at once:
  - `retriever | format_documents` → fetches relevant chunks and joins them into one
    context string.
  - `RunnablePassthrough()` → passes the question through unchanged.
- Both feed the `prompt`, which feeds the `llm`, whose output is parsed to a plain
  string by `StrOutputParser()`.

When you call `rag_chain.invoke("your question")`, the whole pipeline runs and returns
the final text answer.

---

## 🏗 Architecture & File Layout

```
RAG (webscraping agent)/
├── rag_app.py        # Core RAG engine — build_rag_chain() (shared by both front-ends)
├── cli.py            # Terminal chatbot loop
├── app.py            # Streamlit web UI
├── requirements.txt  # Python dependencies
├── .env              # Holds GROQ_API_KEY (you create this — not committed)
├── venv/             # Virtual environment
└── README.md         # This file
```

**Data flow:**

```
        ┌─────────────┐
        │  cli.py     │
        │  app.py     │  ──┐
        └─────────────┘    │  both call
                           ▼
                  build_rag_chain()  ← rag_app.py
                           │
   Website ──► Load ──► Split ──► Embed ──► InMemoryVectorStore
                                                │
                          question ──► retrieve relevant chunks
                                                │
                              prompt + context ──► ChatGroq (Llama 3.3 70B)
                                                │
                                            answer text
```

---

## 🧰 The Tech Stack

| Component            | Library / Tool                         | Role                                         |
| -------------------- | -------------------------------------- | -------------------------------------------- |
| Orchestration        | `langchain`, `langchain-core`          | RAG chain wiring (LCEL)                       |
| Web scraping         | `langchain-community` + `WebBaseLoader`| Fetch & parse the page                        |
| HTML parsing         | `beautifulsoup4`, `lxml`               | Extract readable text                         |
| Chunking             | `langchain-text-splitters`             | Recursive character splitting                 |
| Embeddings           | `langchain-huggingface`, `sentence-transformers` | Local `all-MiniLM-L6-v2` model      |
| Vector store         | `langchain-core` `InMemoryVectorStore` | In-RAM semantic search (no native binaries)   |
| LLM                  | `langchain-groq` + `ChatGroq`          | Llama 3.3 70B via Groq                         |
| Config               | `python-dotenv`                        | Load `GROQ_API_KEY` from `.env`               |
| Web UI               | `streamlit`                            | Browser front-end (`app.py`)                  |

---

## ⚙️ Setup & Installation

> Target environment: **Windows 11, Python 3.14, VS Code**.

### 1. Create & activate a virtual environment
```powershell
python -m venv venv
venv\Scripts\activate
```

### 2. Install dependencies
```powershell
pip install -r requirements.txt
```

### 3. Add your Groq API key
Create a file named `.env` in the project root:
```
GROQ_API_KEY=your_groq_api_key_here
```
Get a free key at <https://console.groq.com/keys>.

---

## ▶️ Running the App

### Terminal version
```powershell
python -u cli.py
```
You'll get an interactive prompt:
```
🤖 RAG Chatbot — ask about the scraped website (type 'quit' to exit)

❓ You: What does Albert Einstein say about the world?
⏳ Thinking...
🤖 Bot: Albert Einstein says that "The world as we have created it is a process of
our thinking" and that it "cannot be changed without changing our thinking." ...
```
Type `quit`, `exit`, or an empty line to leave.

### Web (Streamlit) version
```powershell
streamlit run app.py
```
Opens a browser page where you type a question and click **Ask**. The chain is built
once and cached with `@st.cache_resource`, so scraping/embedding only happens on first load.

---

## 🔧 The ChromaDB → InMemoryVectorStore Migration (Important)

### The problem
The project originally stored vectors in **ChromaDB** (`langchain-chroma` + `chromadb`).
On this Windows 11 machine, ChromaDB crashed on import:

```
ImportError: DLL load failed while importing chromadb_rust_bindings:
An Application Control policy has blocked this file.
```

**Why:** ChromaDB ships a compiled **Rust binary** (`chromadb_rust_bindings`) that isn't
signed in a way **Windows Smart App Control** trusts, so the OS blocked the DLL from
loading. Smart App Control couldn't be disabled on this machine, so ChromaDB had to go.

### The fix
ChromaDB was replaced with LangChain's **`InMemoryVectorStore`** — a **pure-Python**
vector store with **no compiled/native binaries**, so there's nothing for Smart App
Control to block.

#### Changes made to `rag_app.py`
- ❌ Removed: `from langchain_chroma import Chroma`
- ✅ Added: `from langchain_core.vectorstores import InMemoryVectorStore`
- Replaced the store creation:
  ```python
  # Before (ChromaDB — persisted to disk in .chroma/)
  vectorstore = Chroma.from_documents(
      documents=splits,
      embedding=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"),
      persist_directory=".chroma",
  )

  # After (in-memory, no persistence)
  embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
  vectorstore = InMemoryVectorStore.from_documents(
      documents=splits,
      embedding=embeddings,
  )
  ```
- The `embeddings` object is now created **once** and reused.

#### Changes made to `requirements.txt`
- Removed `chromadb` and `langchain-chroma`.

### Trade-off to be aware of
`InMemoryVectorStore` does **not persist to disk**. The old ChromaDB setup cached vectors
in `.chroma/` and could reuse them; now **every run re-scrapes and re-embeds** the page
from scratch. For a single small page this is fast and totally fine. If you later scrape
large sites and want persistence without native binaries, consider **FAISS**
(`langchain-community` + `faiss-cpu`) or **SQLite-backed** options.

---

## ⚠️ Known Warnings & Gotchas

### 1. `USER_AGENT environment variable not set` — fixed
`WebBaseLoader` warns if no `USER_AGENT` is set. The warning is emitted **at import
time** of `langchain_community`, so the env var must be set **before** that import. In
`rag_app.py` it is set at the very top of the file:
```python
os.environ["USER_AGENT"] = "MyRAGApp/1.0"   # set BEFORE importing langchain_community
```
(Setting it after the imports — as it was originally — does not silence the warning.)

### 2. Emoji `UnicodeEncodeError` on Windows terminals
`cli.py` and `app.py` print emojis (🤖 ❓ ⏳). Windows' default console code page
(`cp1252`) can't encode them and `python -u cli.py` may crash with:
```
UnicodeEncodeError: 'charmap' codec can't encode character '\U0001f916' ...
```
This is **unrelated to the RAG logic** — it's purely a console-encoding issue. Fixes:
- **Quick (per run):**
  ```powershell
  $env:PYTHONUTF8=1; python -u cli.py
  ```
- **Permanent (code):** add to the top of `cli.py`:
  ```python
  import sys
  sys.stdout.reconfigure(encoding="utf-8")
  ```
- Streamlit (`app.py`) renders in the browser, so it is **not** affected by this.

### 3. `Please set a HF_TOKEN ...` — harmless
The first run downloads the `all-MiniLM-L6-v2` model from the Hugging Face Hub. Without a
token you get a rate-limit notice. It's informational only; the model still downloads and
caches locally. To silence it, add `HF_TOKEN=...` to your `.env`.

---

## 🛠 Customizing the Project

| Want to…                        | Change this                                                              |
| ------------------------------- | ----------------------------------------------------------------------- |
| Scrape a different site         | `build_rag_chain(url="https://your-site.com/")` (default arg in `rag_app.py`) |
| Change chunk size/overlap       | `RecursiveCharacterTextSplitter(chunk_size=..., chunk_overlap=...)`      |
| Use a different embedding model | `HuggingFaceEmbeddings(model_name="...")`                               |
| Use a different Groq model      | `ChatGroq(model="...")`                                                  |
| Make answers more creative      | Raise `temperature` in `ChatGroq(...)`                                   |
| Change answer style/length      | Edit the prompt template text                                           |
| Retrieve more/fewer chunks      | `vectorstore.as_retriever(search_kwargs={"k": 4})`                       |

---

## 🧯 Troubleshooting

| Symptom                                                        | Cause / Fix                                                                 |
| ------------------------------------------------------------- | --------------------------------------------------------------------------- |
| `DLL load failed ... chromadb_rust_bindings ... blocked`      | Old ChromaDB import lingering — ensure no `Chroma`/`chromadb` references remain; this project already migrated to `InMemoryVectorStore`. |
| `UnicodeEncodeError: 'charmap' codec can't encode '\U0001f916'`| Console encoding — use `$env:PYTHONUTF8=1` or `sys.stdout.reconfigure(encoding="utf-8")`. |
| `GROQ_API_KEY` errors / auth failures                          | Missing/invalid key — check `.env` and your Groq console.                   |
| Slow first run                                                 | One-time download of the embedding model + scraping/embedding. Subsequent questions in the same session are fast. |
| `USER_AGENT environment variable not set` warning             | Ensure `os.environ["USER_AGENT"]` is set **above** the langchain imports.   |

---

## 📜 Summary of What Happened in This Project

1. Built a complete local RAG pipeline: **scrape → split → embed → store → retrieve → LLM answer**.
2. Hit a hard blocker: **Windows Smart App Control** blocked ChromaDB's unsigned Rust DLL.
3. **Migrated** the vector store from ChromaDB to LangChain's pure-Python
   **`InMemoryVectorStore`**, removing all native-binary dependencies (and `chromadb` /
   `langchain-chroma` from `requirements.txt`).
4. **Silenced** the `USER_AGENT` warning by setting the env var before the
   `langchain_community` import.
5. Verified the full pipeline runs end-to-end and answers questions correctly via both
   the CLI and (optionally) the Streamlit UI.
6. Documented the **emoji/console-encoding** gotcha as a separate, environment-level issue.
