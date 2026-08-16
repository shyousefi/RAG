from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from config import LLM_MODEL

def rewrite_query(query: str, chat_history: list = None) -> str:
    """Rewrite the user query to make it more suitable for retrieval."""
    
    llm = ChatOllama(model=LLM_MODEL, temperature=0)
    
    history_text = ""
    if chat_history:
        history_text = "\n".join([f"{m['role']}: {m['content']}" for m in chat_history[-4:]])
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", 
         "You are a query rewriting expert. Rewrite the user's question to make it clearer "
         "and more suitable for searching in documents. Keep the original meaning. "
         "If chat history is provided, use it to resolve pronouns and context. "
         "Only return the rewritten query, nothing else."),
        ("human", "Chat history:\n{history}\n\nOriginal question: {query}")
    ])
    
    chain = prompt | llm
    result = chain.invoke({"query": query, "history": history_text})
    return result.content.strip()