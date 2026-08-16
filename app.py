import streamlit as st
from src.vectorstore import get_vectorstore
from src.rag_chain import create_rag_chain
from src.memory import get_chat_history, add_to_history, clear_history
from config import DATA_DIR, CHROMA_DB_DIR

st.set_page_config(page_title="RAG System", layout="wide")
st.title("📚 RAG with Multiple PDFs")

# Initialize vectorstore
with st.spinner("Loading documents and creating embeddings..."):
    vectorstore = get_vectorstore(
        data_dir=str(DATA_DIR),
        persist_dir=str(CHROMA_DB_DIR)
    )

rag_chain = create_rag_chain(vectorstore)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            chat_history = get_chat_history(st.session_state)
            
            response = rag_chain.invoke({
                "input": prompt,
                "chat_history": chat_history
            })
            
            answer = response["answer"]
            st.markdown(answer)
    
    st.session_state.messages.append({"role": "assistant", "content": answer})
    add_to_history(st.session_state, prompt, answer)

# Sidebar
with st.sidebar:
    st.header("Documents")
    st.write(f"PDFs in data/: {len(list(DATA_DIR.glob('*.pdf')))}")
    
    if st.button("Rebuild Vector Database"):
        st.cache_resource.clear()
        st.rerun()
    
    st.divider()
    
    if st.button("Clear Chat History"):
        clear_history(st.session_state)
        st.rerun()