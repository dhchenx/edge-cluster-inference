

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_similarity
import openai
from sentence_transformers import SentenceTransformer, util
from ollama import Client
from typing import List, Tuple, Dict
import re

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import ollama
import ray



# ---------------- EMBEDDINGS TASK ----------------
@ray.remote
class EmbeddingWorker:
    def __init__(self):
        self.model = SentenceTransformer("/home/pi/Desktop/ray_project/embeddings/all-MiniLM-L6-v2")

    def get_embeddings(self, texts):
        return self.model.encode(texts, normalize_embeddings=True)

# ---------------- OLLAMA TASK ----------------
@ray.remote
class OllamaWorker:
    def __init__(self, model="mistral"):
        self.model = model

    def reorder(self, paragraphs):
        prompt = (
            "Reorganize the following paragraphs into a logical order. "
            "Keep content intact, output only the reorganized paragraphs:\n\n"
        )
        for i, p in enumerate(paragraphs):
            prompt += f"Paragraph {i+1}:\n{p}\n\n"

        response = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a helpful writing assistant."},
                {"role": "user", "content": prompt},
            ],think=False
        )
        return response["message"]["content"]


class AnswerNetworkRay:
    def __init__(self):
        # ---------------- SETUP RAY CLUSTER ----------------
        # On head node: ray start --head --port=6379
        # On worker nodes: ray start --address='head-node-ip:6379'
        ray.init(address="auto")  # auto-connect to Pi cluster

    # ---------------- MAIN PIPELINE ----------------
    def reorder_paragraphs_distributed(self,paragraphs, model="qwen2.5:0.5b", num_embedding_workers=4, num_llm_workers=2):
        num_paragraphs = len(paragraphs)

        # === Phase 1: Distributed Embeddings ===
        chunks = np.array_split(paragraphs, num_embedding_workers)
        embedding_workers = [EmbeddingWorker.remote() for _ in range(num_embedding_workers)]

        # Parallel embeddings computation
        embedding_results = ray.get([w.get_embeddings.remote(list(c)) for w, c in zip(embedding_workers, chunks)])
        embeddings = np.vstack(embedding_results)

        # === Phase 2: Semantic Ordering ===
        sim_matrix = cosine_similarity(embeddings)
        order = np.argsort(-sim_matrix.sum(axis=1))  # descending centrality score
        ordered_paragraphs = [paragraphs[i] for i in order]

        # === Phase 3: Parallel LLM Refinement ===
        batch_size = max(1, len(ordered_paragraphs) // num_llm_workers)
        batches = [ordered_paragraphs[i:i+batch_size] for i in range(0, len(ordered_paragraphs), batch_size)]

        llm_workers = [OllamaWorker.remote(model=model) for _ in range(num_llm_workers)]
        llm_results = ray.get([w.reorder.remote(batch) for w, batch in zip(llm_workers, batches)])

        # === Phase 4: Merge Results ===
        final_output = "\n\n".join(llm_results)
        return final_output

# Example usage at bottom if called as script
if __name__ == "__main__":
    original_q = "How can AI improve breast cancer early detection and diagnosis?"

    subqa_list = [
        {
            "id": 1,
            "sub_q": "Imaging modalities",
            "sub_a": "AI assists in mammography by improving lesion detection accuracy. AI also supports ultrasound image segmentation to identify suspicious regions."
        },
        {
            "id": 2,
            "sub_q": "Multi-modal fusion",
            "sub_a": "Recent studies combine mammography, ultrasound, and MRI data using AI models. Multi-modal fusion improves sensitivity and reduces false negatives."
        },
        {
            "id": 3,
            "sub_q": "Pathology analysis",
            "sub_a": "AI helps in digital pathology by classifying tissue slides. Deep learning detects early-stage ductal carcinoma in situ and predicts risk of progression."
        },
        {
            "id": 4,
            "sub_q": "Clinical decision support",
            "sub_a": "AI integrates imaging, pathology, and patient history to provide diagnostic recommendations. AI also supports radiologists by ranking cases by risk levels."
        }
    ]
    
    ans_ray=AnswerNetworkRay()
    
    reorganized = ans_ray.reorder_paragraphs_distributed(
        [a['sub_a'] for a in subqa_list],
        model="qwen2.5:0.5b",
        num_embedding_workers=4,
        num_llm_workers=2
    )

    print(reorganized)
