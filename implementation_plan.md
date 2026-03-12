# ISRO Research Paper AI Assistant Implementation Plan

This project implements a Production-style GenAI system for understanding complex ISRO research papers using RAG, LangGraph, VectorDB, Routers, Hybrid Search, Hallucination Reduction, and Evaluation.

## Project Structure
All files will be created in the current workspace directory.

- `data/isro_documents/`
- [ingestion/document_loader.py](file:///c:/Users/1nh19/Desktop/GENAI%20PROJECTS/ISRO%20RP%20AI%20ASSISTANT/ingestion/document_loader.py)
- `ingestion/chunker.py`
- `embeddings/embedder.py`
- `vectordb/chroma_db.py`
- `retrieval/hybrid_search.py`
- `routers/query_router.py`
- `graders/relevance_grader.py`
- `generators/answer_generator.py`
- `simplifier/simplify.py`
- `graphs/langgraph_flow.py`
- `evaluation/ragas_eval.py`
- `app.py`

## Execution Steps
1. Create the fundamental skeleton (Files from Step 3 to Step 14).
2. Use Python packages (`langchain`, `langgraph`, `chromadb`, etc.).
3. We will run the installation of all python packages.
4. We will pull the `llama3` model using `ollama`.
5. Finally, we will build out the advanced steps 15-20 as requested by the user.

## Verification
- Test local execution using Streamlit.
- Verify Ollama responses.
- Test document loading and chunking.
- Verify vector DB creation and hybrid retrieval.
