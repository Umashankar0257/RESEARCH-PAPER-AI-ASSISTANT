from ragas.metrics import faithfulness, answer_relevance, context_precision, context_recall
from ragas import evaluate
from datasets import Dataset

def evaluate_responses(questions, answers, contexts, ground_truths):
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    }
    
    dataset = Dataset.from_dict(data)
    
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevance, context_precision, context_recall]
    )
    
    return result
