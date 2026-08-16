from langchain_core.messages import HumanMessage, AIMessage
from typing import List


def get_chat_history(session_state) -> List:
    """Return chat history in LangChain message format."""
    if "chat_history" not in session_state:
        session_state.chat_history = []
    return session_state.chat_history


def add_to_history(session_state, user_input: str, ai_response: str):
    """Add a new user-AI exchange to chat history."""
    if "chat_history" not in session_state:
        session_state.chat_history = []
    
    session_state.chat_history.append(HumanMessage(content=user_input))
    session_state.chat_history.append(AIMessage(content=ai_response))


def clear_history(session_state):
    """Clear the entire chat history."""
    session_state.chat_history = []
    session_state.messages = []