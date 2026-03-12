from langchain_community.vectorstores import Chroma
from embeddings.embedder import get_embedding_model

def create_vector_db(chunks):

    embeddings = get_embedding_model()

    vectordb = Chroma.from_documents(
        chunks,
        embedding=embeddings,
        persist_directory="vectordb/chroma"
    )

    vectordb.persist()

    return vectordb
