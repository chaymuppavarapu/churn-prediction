from __future__ import annotations

import os
from typing import Dict, List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

try:
    from openai import OpenAI

    HAS_OPENAI = True
except Exception:
    HAS_OPENAI = False


class ChurnRAG:
    def __init__(self, patterns: List[str], embedding_model: str = "all-MiniLM-L6-v2") -> None:
        self.patterns = patterns
        self.embedder = SentenceTransformer(embedding_model)
        self.pattern_embeddings = self.embedder.encode(patterns, normalize_embeddings=True)
        dim = self.pattern_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(np.asarray(self.pattern_embeddings, dtype=np.float32))
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) if HAS_OPENAI and os.getenv("OPENAI_API_KEY") else None

    def retrieve(self, query_text: str, top_k: int = 3) -> List[str]:
        query_embedding = self.embedder.encode([query_text], normalize_embeddings=True)
        scores, indices = self.index.search(np.asarray(query_embedding, dtype=np.float32), top_k)
        _ = scores
        return [self.patterns[i] for i in indices[0] if i >= 0]

    def explain_with_rag(
        self,
        user_payload: Dict,
        churn_probability: float,
        key_factors: List[str],
        top_k: int = 3,
    ) -> Tuple[str, List[str]]:
        query = (
            f"session_count={user_payload['session_count']}, "
            f"last_active_days={user_payload['last_active_days']}, "
            f"avg_session_time={user_payload['avg_session_time']}, "
            f"purchase_frequency={user_payload['purchase_frequency']}, "
            f"support_tickets={user_payload['support_tickets']}, "
            f"predicted_churn_probability={churn_probability:.2f}"
        )
        retrieved_patterns = self.retrieve(query, top_k=top_k)

        if self.openai_client:
            context = "\n".join(f"- {p}" for p in retrieved_patterns)
            prompt = (
                "You are a churn risk analyst. Explain churn risk in plain business language.\n"
                f"User behavior: {query}\n"
                f"Retrieved churn patterns:\n{context}\n"
                f"Top model factors: {', '.join(key_factors)}\n"
                "Return 3-4 concise sentences with actionable recommendations."
            )
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            explanation = response.choices[0].message.content.strip()
            return explanation, retrieved_patterns

        # Safe fallback when OpenAI key is unavailable.
        explanation = (
            f"This user has an estimated churn probability of {churn_probability:.2f}. "
            f"The strongest drivers are {', '.join(key_factors)}. "
            f"Similar historical patterns suggest disengagement and inactivity increase risk. "
            "Recommended actions: trigger re-engagement campaigns, offer personalized incentives, "
            "and proactively resolve support issues."
        )
        return explanation, retrieved_patterns


def default_churn_patterns() -> List[str]:
    return [
        "Users with low session count and high inactivity tend to churn.",
        "High support ticket volume often correlates with frustration and churn risk.",
        "Short average session time combined with low purchases signals weak product value realization.",
        "Users who stay active and purchase frequently show low churn risk.",
        "Sudden drop in session count over recent periods is an early churn indicator.",
        "Inactive users without recent purchases are more likely to churn within 30 days.",
    ]
