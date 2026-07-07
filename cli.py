from rag_app import build_rag_chain

rag_chain = build_rag_chain()

print("\n🤖 RAG Chatbot — ask about the scraped website (type 'quit' to exit)\n")

while True:
    question = input("❓ You: ").strip()
    if question.lower() in {"quit", "exit", ""}:
        break
    print("⏳ Thinking...")
    answer = rag_chain.invoke(question)
    print(f"🤖 Bot: {answer}\n")