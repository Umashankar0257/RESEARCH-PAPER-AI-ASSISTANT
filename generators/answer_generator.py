from langchain_community.llms import Ollama

llm = Ollama(model="tinyllama", keep_alive=0)

def generate_answer(context, question):

    prompt = f"""
You are an expert explaining ISRO research papers to beginners.

Context:
{context}

Question:
{question}

Answer clearly.
"""

    response = llm.invoke(prompt)

    return response
