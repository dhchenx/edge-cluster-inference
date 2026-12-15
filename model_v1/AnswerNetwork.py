

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_similarity
import openai
from sentence_transformers import SentenceTransformer, util
from ollama import Client
from typing import List, Tuple, Dict

class AnswerNetwork:
    def __init__(self):
        self.client = Client(host='http://192.168.1.230:11434')
        self.model='gemma3:270m'
        self.semantic_model = SentenceTransformer("/home/pi/Desktop/ansible_project/ollama/model/all-MiniLM-L6-v2") 

    def update_llm(self,host,model):
        self.client = Client(host=host)
        self.model=model

    def get_model_result(self,input):
        custom_options = {
            "temperature": 0.2
        }
        response =  self.client.chat(model=self.model, messages=[
        {
            'role': 'user',
            'content': input,
        },
        ],think = False,options=custom_options)
        answer= response.message.content
        return answer


    # ------------------------------
    # 2. Cluster chunks by embeddings
    # ------------------------------
    def cluster_chunks(self,embeddings, threshold=0.35):
        sim_matrix = cosine_similarity(embeddings)
        distance_matrix = 1 - sim_matrix
        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="average",
            distance_threshold=threshold
        )
        labels = clustering.fit_predict(distance_matrix)
        return labels

    # ------------------------------
    # 3. Deduplicate & merge cluster sentences with citations
    # ------------------------------
    def merge_cluster_sentences_with_citations(self,sentences, sub_ids, model="gpt-4o"):
        prompt = f"""
    You are a medical summarization assistant.

    I will give you several sentences extracted from answers to related sub-questions.
    Please merge them into ONE concise, medically accurate paragraph.

    **Rules:**
    - Keep **all unique facts**.
    - Remove duplicate information.
    - For each fact, add **inline citations** using the contributing sub-question IDs {sorted(sub_ids)}, e.g. "[Q1]", "[Q2,Q3]".
    - Do NOT add new facts or make assumptions.
    - Keep clinical and technical terminology precise.

    Sentences:
    {chr(10).join(f"- {s}" for s in sentences)}

    Output only the merged paragraph with citations.
    """

        return self.get_model_result(prompt)

    # ------------------------------
    # 4. Order clusters logically using LLM
    # ------------------------------
    def order_clusters(self,original_question, cluster_summaries, model="gpt-4o"):
        summaries_text = "\n".join([f"{i+1}) {s}" for i, s in enumerate(cluster_summaries)])
        prompt = f"""
    You are an expert medical writer.
    Original question: {original_question}

    Given the following cluster summaries, order them into a logical flow for a coherent answer:
    {summaries_text}

    Return only a list of cluster indices in logical order, e.g.: "2, 1, 3".
    """

        order_str = self.get_model_result(prompt)
        return [int(i) - 1 for i in order_str.replace(",", " ").split() if i.isdigit()]

    # ------------------------------
    # 5. Final consolidation while preserving citations
    # ------------------------------
    def consolidate_answer_with_citations(self,original_question, ordered_cluster_summaries, model="gpt-4o"):
        summaries_text = "\n".join([f"- {s}" for s in ordered_cluster_summaries])
        prompt = f"""
    You are a senior medical AI assistant.
    Original question: {original_question}

    I have collected merged summaries from different clusters, each already contains inline citations like [Q1,Q3].

    Please reorganize and rewrite them into ONE coherent, concise, and well-structured final medical answer.
    **Important rules:**
    - **Do NOT remove or alter existing citations**.
    - Preserve all medical facts exactly.
    - Ensure smooth transitions between paragraphs.

    Merged summaries:
    {summaries_text}

    Final answer:
    """

        return self.get_model_result(prompt)

    # ------------------------------
    # 6. Main function
    # ------------------------------
    def reorganize_answers_with_llm_and_citations(self,original_question, subqa_list, threshold=0.35):
        # Step 1. Prepare chunks & map sub-IDs
        chunks = []
        mapping = []
        for idx, item in enumerate(subqa_list):
            sub_id = item.get("id", idx)
            sentences = item["sub_a"].split(". ")
            for s in sentences:
                s = s.strip()
                if s:
                    chunks.append(s)
                    mapping.append(sub_id)

        # Step 2. Get embeddings
        embeddings = self.get_embeddings(chunks)

        # Step 3. Cluster by semantic similarity
        labels = self.cluster_chunks(embeddings, threshold=threshold)

        # Step 4. Merge sentences per cluster WITH citations
        cluster_dict = {}
        for i, label in enumerate(labels):
            cluster_dict.setdefault(label, {"sentences": [], "sub_ids": []})
            cluster_dict[label]["sentences"].append(chunks[i])
            cluster_dict[label]["sub_ids"].append(mapping[i])

        cluster_summaries = []
        for label, data in cluster_dict.items():
            merged = self.merge_cluster_sentences_with_citations(data["sentences"], set(data["sub_ids"]))
            cluster_summaries.append(merged)

        # Step 5. Order clusters logically
        ordered_indices = self.order_clusters(original_question, cluster_summaries)
        ordered_cluster_summaries = [cluster_summaries[i] for i in ordered_indices]

        # Step 6. Final consolidation with citations
        final_answer = self.consolidate_answer_with_citations(original_question, ordered_cluster_summaries)
        return final_answer

    
    def get_embeddings(self,sub_questions: List[str]) -> np.ndarray:
        return self.semantic_model.encode(sub_questions, convert_to_tensor=True)


if __name__=="__main__":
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

    ans_net=AnswerNetwork()

    final_answer = ans_net.reorganize_answers_with_llm_and_citations(original_q, subqa_list)
    print(final_answer)