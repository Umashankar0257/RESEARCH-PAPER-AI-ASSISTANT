import streamlit as st
import os

# We import the graph application
from graphs.langgraph_flow import app, setup_retriever

st.set_page_config(page_title="ISRO AI Assistant", layout="wide")
st.title("🚀 ISRO Research Paper AI Assistant")

st.markdown("""
This system understands complex ISRO research documents using RAG + LangGraph + VectorDB.
Ask it questions about space technologies, launch vehicles, orbital trajectories, and more!
""")

st.sidebar.header("Document Setup")
st.sidebar.write("Place PDF documents inside the `data/isro_documents/` folder and restart.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

query = st.chat_input("Ask a question about the document (e.g. 'What is cryogenic propulsion?')")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing request..."):
            
            inputs = {"question": query}
            
            final_response = "Error processing request."
            
            try:
                # Run the graph
                for output in app.stream(inputs):
                    for key, value in output.items():
                        st.write(f"Node '{key}': processed")
                        
                final_state = app.invoke(inputs)
                final_response = final_state.get("simplified_generation", "No answer generated.")
            except Exception as e:
                final_response = f"An error occurred: {e}\nEnsure documents are loaded or use the mock output temporarily."
                
            st.markdown(final_response)
            
    st.session_state.messages.append({"role": "assistant", "content": final_response})
