import asyncio
from typing import List, Dict
import pandas as pd

from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_relevancy,
    context_recall,
    faithfulness
)
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

class RAGEvaluator:
    """Evaluate RAG pipeline performance using RAGAS metrics"""
    
    def __init__(self):
        self.llm = ChatGroq(model="openai/gpt-oss-120b")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-base-en-v1.5"
        )
        
    def create_test_dataset(self) -> pd.DataFrame:
        """Create synthetic test dataset for evaluation"""
        test_data = {
            "question": [
                "Why was the $29.99 charge deducted?",
                "Is the $49.99 setup fee refundable?",
                "What is the late payment fee amount?",
                "When is the subscription payment due?",
                "What does the cloud storage charge cover?"
            ],
            "ground_truth": [
                "The $29.99 charge is for the monthly subscription service.",
                "The setup fee is refundable within 30 days of payment.",
                "Late payment fee is $25.00.",
                "Subscription payment is due on the 1st of each month.",
                "Cloud storage charge covers data storage at $0.10 per GB per month."
            ],
            "contexts": [
                ["Monthly subscription: $29.99/month"],
                ["Setup fee: $49.99, refundable within 30 days"],
                ["Late payment fee: $25.00"],
                ["Payment due on 1st of each month"],
                ["Cloud storage: $0.10/GB/month"]
            ],
            "answer": [
                "The $29.99 charge is your monthly subscription fee.",
                "Yes, the setup fee can be refunded within 30 days.",
                "The late payment fee is $25.00.",
                "The subscription payment is due on the 1st of each month.",
                "The cloud storage charge is for your usage at $0.10 per GB."
            ]
        }
        return pd.DataFrame(test_data)
    
    def evaluate_rag(self, test_dataset: pd.DataFrame) -> Dict:
        """Evaluate RAG pipeline metrics"""
        
        result = evaluate(
            dataset=test_dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_relevancy,
                context_recall
            ],
            llm=self.llm,
            embeddings=self.embeddings
        )
        
        return result
    
    def run_evaluation(self):
        """Run full evaluation pipeline"""
        print("🔍 Starting RAG Evaluation...")
        
        test_data = self.create_test_dataset()
        results = self.evaluate_rag(test_data)
        
        print("\n📊 Evaluation Results:")
        print("-" * 50)
        for metric, value in results.items():
            print(f"{metric}: {value:.3f}")
            
        # Save results
        results_df = pd.DataFrame([results])
        results_df.to_csv("evaluation_results.csv", index=False)
        print("\n✅ Results saved to evaluation_results.csv")
        
        return results

def monitor_performance():
    """Monitor model performance and costs"""
    import time
    from datetime import datetime
    
    performance_log = []
    
    def log_performance(query_time: float, token_count: int, cost: float):
        log_entry = {
            "timestamp": datetime.now(),
            "query_time_seconds": query_time,
            "token_count": token_count,
            "cost_usd": cost,
            "success": True
        }
        performance_log.append(log_entry)
        
        # Calculate averages
        if len(performance_log) > 100:
            avg_time = sum(l["query_time_seconds"] for l in performance_log[-100:]) / 100
            avg_cost = sum(l["cost_usd"] for l in performance_log[-100:]) / 100
            print(f"📈 Last 100 queries - Avg time: {avg_time:.2f}s, Avg cost: ${avg_cost:.4f}")
    
    return log_performance

if __name__ == "__main__":
    evaluator = RAGEvaluator()
    evaluator.run_evaluation()