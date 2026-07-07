import os
import warnings
import logging

# Set before importing langchain_community so the WebBaseLoader USER_AGENT
# warning (emitted at import time) is silenced.
os.environ["USER_AGENT"] = "MyRAGApp/1.0"

from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

warnings.filterwarnings("ignore")
logging.getLogger("langchain_community").setLevel(logging.ERROR)

load_dotenv()  # loads GROQ_API_KEY from .env


def build_rag_chain(url="https://quotes.toscrape.com/"):
    # 1. Load
    loader = WebBaseLoader(web_paths=(url,))
    docs = loader.load()
    print("Documents Loaded:", len(docs))

    # 2. Split
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    splits = splitter.split_documents(docs)
    print("Chunks Created:", len(splits))

    # 3. Embed + store
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = InMemoryVectorStore.from_documents(
        documents=splits,
        embedding=embeddings,
    )
    retriever = vectorstore.as_retriever()
    print("Vectorstore Ready!")

    # 4. Prompt
    prompt = ChatPromptTemplate.from_template(
        """You are an assistant for question-answering tasks.
Use the following pieces of retrieved context to answer the question.
If you don't know the answer, just say that you don't know.
Use three sentences maximum and keep the answer concise.
Question: {question}
Context: {context}
Answer:"""
    )

    # 5. LLM
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

    def format_documents(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # 6. Chain
    rag_chain = (
        {
            "context": retriever | format_documents,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    print("RAG Chain Ready!")
    return rag_chain