import streamlit as st
from rag_app import build_rag_chain

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖")
st.title("🤖 RAG Chatbot")
st.caption("Ask anything about the scraped website!")

# Build the chain once and cache it (heavy: scraping + embedding)
@st.cache_resource
def load_chain():
    return build_rag_chain()

rag_chain = load_chain()

question = st.text_input("Your question:", placeholder="Type your question here...")

if st.button("Ask") and question.strip():
    with st.spinner("Thinking..."):
        answer = rag_chain.invoke(question)
    st.markdown(f"**❓ Question:** {question}")
    st.success(answer)