from langchain_community.llms import Ollama

llm = Ollama(model="tinyllama", keep_alive=0)

def simplify_answer(text):

    prompt = f"""
Explain this in simple terms for a beginner.

{text}
"""

    return llm.invoke(prompt)
