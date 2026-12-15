

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_similarity
import openai
from sentence_transformers import SentenceTransformer, util
from ollama import Client
from typing import List, Tuple, Dict
import re

class AnswerNetworkSim:
    def __init__(self):
        pass

    def normalize(self,text: str) -> str:
        t = text.strip()
        t = re.sub(r'\s+', ' ', t)
        return t

    def split_into_chunks(self,answer: str) -> List[str]:
        # Simple sentence split; for better results use an NLP sentence tokenizer
        # treat newline blocks as paragraphs, then split by punctuation.
        paragraphs = [p.strip() for p in re.split(r'\n{1,}', answer) if p.strip()]
        chunks = []
        for p in paragraphs:
            # split on sentence-ending punctuation followed by space (simple)
            parts = re.split(r'(?<=[.!?])\s+', p)
            for s in parts:
                s = s.strip()
                if len(s) > 10:  # drop very short fragments
                    chunks.append(s)
        return chunks or [answer.strip()]

    # --- fallback embedding: TF-IDF vectors ---
    def compute_tfidf_vectors(self,texts: List[str]):
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            vec = TfidfVectorizer(max_df=0.85, min_df=1, ngram_range=(1,2))
            X = vec.fit_transform(texts)
            return X, vec
        except Exception as e:
            raise RuntimeError("scikit-learn required for TF-IDF fallback. Install sklearn.") from e

    def cosine_sim_matrix(self,X):
        from sklearn.metrics.pairwise import cosine_similarity
        return cosine_similarity(X)

    # clustering
    def cluster_texts(self,sim_mat, distance_threshold=0.4):
        # agglomerative: needs distance matrix (1 - sim)
        from sklearn.cluster import AgglomerativeClustering
        import numpy as np
        dist = 1.0 - sim_mat
        n = sim_mat.shape[0]
        # if only one chunk, return single cluster
        if n == 1:
            return [0]
        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric='precomputed',
            linkage='average',
            distance_threshold=distance_threshold
        )
        labels = clustering.fit_predict(dist)
        return labels

    # within-cluster merge: choose canonical sentences
    def merge_cluster_sentences(self,sentences: List[str]) -> str:
        # simple strategy:
        # 1) pick the sentence with largest unique token count
        # 2) append tokens from other sentences that are not covered
        import re
        def tokenize(s):
            return re.findall(r'\w+', s.lower())
        token_sets = [set(tokenize(s)) for s in sentences]
        sizes = [len(s) for s in token_sets]
        best_idx = sizes.index(max(sizes))
        base = sentences[best_idx].rstrip('.')
        base_tokens = set(tokenize(base))
        additions = []
        for i, s in enumerate(sentences):
            if i == best_idx:
                continue
            tks = token_sets[i] - base_tokens
            if len(tks) > 0:
                # append the part of sentence that contains new tokens (heuristic: full sentence)
                additions.append(s.rstrip('.'))
                base_tokens |= tks
        merged = base
        if additions:
            merged = base + '; ' + '; '.join(additions)
        # ensure it ends with a period
        if not merged.endswith('.'):
            merged += '.'
        return merged

    # scoring cluster relevance to original question
    def score_relevance(self,cluster_text: str, original_question: str, tfidf_vectorizer=None):
        if tfidf_vectorizer is None:
            # fallback: simple token overlap ratio
            import re
            q_toks = set(re.findall(r'\w+', original_question.lower()))
            c_toks = set(re.findall(r'\w+', cluster_text.lower()))
            if not q_toks:
                return 0.0
            return len(q_toks & c_toks) / len(q_toks)
        else:
            # use vectorizer to transform and cosine similarity
            from sklearn.metrics.pairwise import cosine_similarity
            X = tfidf_vectorizer.transform([original_question, cluster_text])
            return float(cosine_similarity(X[0], X[1])[0,0])

    # main function
    def reorganize_answers(self,original_question: str, subqa_list: List[Dict], distance_threshold=0.4) -> Tuple[str, Dict]:
        # 1. Normalize, split into chunks, keep mapping
        chunks = []
        mapping = []  # which sub_q id each chunk came from
        for idx, item in enumerate(subqa_list):
            aid = item.get('id', idx)
            text = self.normalize(item['sub_a'])
            cks = self.split_into_chunks(text)
            for c in cks:
                chunks.append(c)
                mapping.append(aid)
        if not chunks:
            return "", {}
        # 2. compute embeddings (tf-idf fallback)
        X, vec = self.compute_tfidf_vectors(chunks)
        sim = self.cosine_sim_matrix(X)
        # 3. cluster
        labels = self.cluster_texts(sim, distance_threshold=distance_threshold)
        from collections import defaultdict, OrderedDict
        clusters = defaultdict(list)
        clusters_sent_ids = defaultdict(list)
        for i, lab in enumerate(labels):
            clusters[lab].append(chunks[i])
            clusters_sent_ids[lab].append(mapping[i])
        # 4. merge within clusters and collect metadata
        cluster_summaries = {}
        for lab, sents in clusters.items():
            merged = self.merge_cluster_sentences(sents)
            cluster_summaries[lab] = {
                "summary": merged,
                "contributors": sorted(set(clusters_sent_ids[lab]))
            }
        # 5. order clusters by relevance to original question (desc)
        order_scores = []
        for lab, info in cluster_summaries.items():
            score = self.score_relevance(info['summary'], original_question, tfidf_vectorizer=vec)
            order_scores.append((lab, score))
        order_scores.sort(key=lambda x: x[1], reverse=True)
        ordered_labs = [lab for lab, _ in order_scores]
        # 6. assemble final answer with traceability
        assembled_parts = []
        metadata = {}
        for lab in ordered_labs:
            info = cluster_summaries[lab]
            header = f"(Contributors: subq_ids={info['contributors']})"
            # assembled_parts.append(header + " " + info['summary'])
            assembled_parts.append(info['summary'])
            metadata[lab] = info
        final_answer = "\n\n".join(assembled_parts)
        return final_answer, metadata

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
    ans_sim_net=AnswerNetworkSim()
    ans, meta = ans_sim_net.reorganize_answers(original_q, subqa_list)
    print("answers: ")
    print(ans)

    print("meta:")
    print(meta)
