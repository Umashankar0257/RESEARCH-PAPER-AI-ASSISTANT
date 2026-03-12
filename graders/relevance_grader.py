from langchain_community.llms import Ollama

llm = Ollama(model="tinyllama", keep_alive=0)

def grade_relevance(question, chunk):

    prompt = f"""
Does the following text contain information that helps answer the question '{question}'? 
Text: {chunk}

Answer strictly with 'yes' or 'no'.
"""

    response = llm.invoke(prompt).strip().lower()

    if "yes" in response:
        return True
    return False
