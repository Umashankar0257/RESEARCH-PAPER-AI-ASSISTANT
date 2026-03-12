from langgraph.graph import StateGraph, START, END
from typing import TypedDict, List
from routers.query_router import route_query
from ingestion import document_loader
from ingestion import chunker
from embeddings import embedder
from vectordb import chroma_db
from retrieval.hybrid_search import HybridRetriever
from graders.relevance_grader import grade_relevance
from generators.answer_generator import generate_answer
from simplifier.simplify import simplify_answer
from langchain_core.documents import Document

class GraphState(TypedDict):
    """
    Represents the state of our graph.
    """
    question: str
    route: str
    documents: List[Document]
    context: str
    generation: str
    simplified_generation: str

# Create initial Vector DB and Retriever (mock setup for now, usually done once)
# Ensure data/isro_documents has files before running this in production
def setup_retriever():
    try:
        from ingestion.document_loader import load_documents
        from ingestion.chunker import split_documents
        from embeddings.embedder import get_embedding_model
        from vectordb.chroma_db import create_vector_db
        
        docs = load_documents("data/isro_documents")
        if not docs:
            return None
            
        chunks = split_documents(docs)
        vectordb = create_vector_db(chunks)
        return HybridRetriever(vectordb, chunks)
    except Exception as e:
        print(f"Error setting up retriever: {e}")
        return None

retriever = setup_retriever()

def router_node(state: GraphState):
    print("---ROUTE QUERY---")
    question = state["question"]
    route = route_query(question)
    print(f"Route: {route}")
    return {"route": route}
    
def summarize_node(state: GraphState):
    print("---EXTRACT KEY POINTS---")
    # For simplicity, we just use the answer generator with a different prompt
    from langchain_community.llms import Ollama
    llm = Ollama(model="tinyllama", keep_alive=0)
    
    # We ideally grab full text or a subset here. For now we mock it if documents not loaded
    text = "Detailed ISRO report data" 
    prompt = f"""
    Read the research document.
    Extract:
    1 Key concepts
    2 Technologies used
    3 Important findings
    4 Applications

    Document:
    {text}
    """
    response = llm.invoke(prompt)
    return {"generation": response, "simplified_generation": response}

def retrieve_node(state: GraphState):
    print("---RETRIEVE---")
    question = state["question"]
    
    if retriever:
        documents = retriever.search(question)
    else:
        documents = [Document(page_content="Mock content: Cryogenic propulsion uses liquid hydrogen and oxygen.")]
        
    return {"documents": documents, "question": question}

def grade_node(state: GraphState):
    print("---CHECK DOCUMENT RELEVANCE---")
    question = state["question"]
    documents = state["documents"]
    
    filtered_docs = []
    has_relevant = False
    for d in documents:
        if grade_relevance(question, d.page_content):
            filtered_docs.append(d)
            has_relevant = True
            
    if not has_relevant:
        print("No relevant documents found. Hallucination Control: Refusing to answer.")
        return {"documents": [], "context": ""}
        
    context = "\n\n".join([d.page_content for d in filtered_docs])
    return {"documents": filtered_docs, "context": context}

def generate_node(state: GraphState):
    print("---GENERATE---")
    question = state["question"]
    context = state["context"]
    
    if not context:
         generation = "I could not find this information in the document."
    else:
         generation = generate_answer(context, question)
         
    return {"generation": generation}
    
def simplify_node(state: GraphState):
    print("---SIMPLIFY---")
    generation = state["generation"]
    
    if "could not find this information" in generation:
         return {"simplified_generation": generation}
         
    simplified = simplify_answer(generation)
    return {"simplified_generation": simplified}

def decide_to_generate(state: GraphState):
    route = state["route"]
    if route == "summary":
        return "summarize"
    else:
        return "retrieve"

workflow = StateGraph(GraphState)

workflow.add_node("router", router_node)
workflow.add_node("summarize", summarize_node)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("grade", grade_node)
workflow.add_node("generate", generate_node)
workflow.add_node("simplify", simplify_node)

workflow.add_edge(START, "router")
workflow.add_conditional_edges(
    "router",
    decide_to_generate,
    {"summarize": "summarize", "retrieve": "retrieve"}
)
workflow.add_edge("retrieve", "grade")
workflow.add_edge("grade", "generate")
workflow.add_edge("generate", "simplify")
workflow.add_edge("simplify", END)
workflow.add_edge("summarize", END)

app = workflow.compile()
