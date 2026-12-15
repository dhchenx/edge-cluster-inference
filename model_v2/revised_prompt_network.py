# ollama/model_v2/revised_prompt_network.py
import re
from collections import defaultdict, deque
from typing import List, Tuple, Dict
from typing import Any
import numpy as np
import networkx as nx
from ollama import Client
from sentence_transformers import util

from PromptNetwork import PromptNetwork


ANAPHOR_PATTERN = re.compile(
    r"\b(he|she|it|they|him|her|them|his|its|their|this|that|these|those|"
    r"such|above|former|latter|both|previous|prior|result|entity|person|city|year)\b",
    flags=re.IGNORECASE,
)


class RevisedPromptNetwork(PromptNetwork):
    def __init__(self, gate_host: str = "http://192.168.1.229:11434", model: str = "qwen2.5:0.5b"):
        super().__init__()
        self.client = Client(host=gate_host, timeout=120.0)
        self.model = model

    def get_model_result(self, input: str) -> str:
        response = self.client.chat(
            model=self.model,
            messages=[{"role": "user", "content": input}],
            think=False,
            keep_alive="30m",
            options={"temperature": 0.0, "num_predict": 160},
        )
        return response["message"]["content"]

    @staticmethod
    def has_referential_cue(text: str) -> bool:
        """Detects unresolved pronouns/anaphora/synthesis markers indicating dependence on prior steps."""
        return bool(ANAPHOR_PATTERN.search(text))

    # ------------------------------------------------------------------
    # Baseline 1: Original Algorithm 1 (Semantic Sim + String Length)
    # ------------------------------------------------------------------
    def infer_dependencies_old_alg1(
        self, sub_questions: List[str], threshold: float = 0.60
    ) -> List[Tuple[int, int]]:
        embs = self.get_embeddings(sub_questions)
        sim_matrix = util.cos_sim(embs, embs).cpu().numpy()
        n = len(sub_questions)
        candidate_edges = []

        for i in range(n):
            for j in range(i + 1, n):
                sim = float(sim_matrix[i][j])
                if sim > threshold:
                    if len(sub_questions[i]) < len(sub_questions[j]):
                        candidate_edges.append((i, j, sim))
                    else:
                        candidate_edges.append((j, i, sim))

        # Cycle removal (greedy descending similarity)
        candidate_edges.sort(key=lambda x: -x[2])
        G = nx.DiGraph()
        G.add_nodes_from(range(n))
        for u, v, _ in candidate_edges:
            if not nx.has_path(G, v, u):
                G.add_edge(u, v)
        return list(G.edges())

    # ------------------------------------------------------------------
    # Baseline 2: Raw Prompt 2 (Unconstrained LLM output)
    # ------------------------------------------------------------------
    def infer_dependencies_raw_llm(self, sub_questions: List[str]) -> List[Tuple[int, int]]:
        raw_edges = self.extract_dependencies(sub_questions)
        n = len(sub_questions)
        G = nx.DiGraph()
        G.add_nodes_from(range(n))
        for u, v in raw_edges:
            if 0 <= u < n and 0 <= v < n and u != v:
                if not nx.has_path(G, v, u):
                    G.add_edge(u, v)
        return list(G.edges())

    # ------------------------------------------------------------------
    # Proposed Fix: Revised Algorithm 1 (Prerequisite-Aware DAG + Transitive Reduction)
    # ------------------------------------------------------------------
    def extract_prerequisite_edges_llm(self, sub_questions: List[str]) -> List[Tuple[int, int]]:
        """Few-shot Prompt 2 explicitly separating sequential prerequisites from parallel siblings."""
        numbered = "\n".join([f"{i+1}. {q}" for i, q in enumerate(sub_questions)])
        prompt = f"""Analyze logical prerequisites among these sub-questions.
Rule: Output "i -> j" ONLY if answering sub-question j strictly requires the answer of sub-question i first.
If sub-questions can be answered independently in parallel, output "NONE".

Example 1 (Parallel siblings):
1. What are the symptoms of diabetes?
2. What are the treatments for diabetes?
Output:
NONE

Example 2 (Sequential prerequisite):
1. Who invented the World Wide Web?
2. Where was that person born?
Output:
1 -> 2

Now analyze:
{numbered}

Output ONLY "from -> to" lines or "NONE":"""

        out = self.get_model_result(prompt)
        if "NONE" in out.upper() and "->" not in out:
            return []

        edges = []
        n = len(sub_questions)
        for line in out.splitlines():
            m = re.search(r"(\d+)\s*->\s*(\d+)", line)
            if m:
                u, v = int(m.group(1)) - 1, int(m.group(2)) - 1
                if 0 <= u < n and 0 <= v < n and u != v:
                    edges.append((u, v))
        return list(set(edges))

    def infer_dependencies_revised_alg1(
        self, sub_questions: List[str], dep_threshold: float = 0.50
    ) -> Tuple[List[Tuple[int, int]], Dict[str, Any]]:
        """
        Revised Algorithm 1:
        1. Few-shot LLM prerequisite voting (+0.65)
        2. Asymmetric referential/anaphoric bridge cue (+0.45)
        3. Parallel sibling suppression (-0.40 when high similarity & no anaphor)
        4. Cycle-free DAG construction + Transitive Reduction
        """
        n = len(sub_questions)
        if n <= 1:
            return [], {"raw_llm_edges": [], "cycle_removed": 0}

        embs = self.get_embeddings(sub_questions)
        sim_matrix = util.cos_sim(embs, embs).cpu().numpy()
        llm_edges = set(self.extract_prerequisite_edges_llm(sub_questions))
        has_anaphor = [self.has_referential_cue(q) for q in sub_questions]

        scored_edges = []
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                score = 0.0

                # Signal 1: Explicit LLM Prerequisite Vote
                if (i, j) in llm_edges:
                    score += 0.65

                # Signal 2: Asymmetric Referential/Anaphoric Bridge (i < j and Q_j references prior output)
                if i < j and has_anaphor[j]:
                    # Synthesis queries ("both", "compare these") depend on all preceding independent queries
                    if re.search(r"\b(both|these|all|above|compare|combining)\b", sub_questions[j], re.I):
                        if not has_anaphor[i]:
                            score += 0.55
                    elif not has_anaphor[i] or i == j - 1:
                        score += 0.45

                # Signal 3: Parallel Sibling Suppression (high similarity without referential need)
                sim = float(sim_matrix[i][j])
                if sim > 0.65 and not has_anaphor[j]:
                    score -= 0.40

                if score >= dep_threshold:
                    scored_edges.append((i, j, score))

        # Sort descending by confidence score and build cycle-free DAG
        scored_edges.sort(key=lambda x: -x[2])
        G = nx.DiGraph()
        G.add_nodes_from(range(n))
        cycles_removed = 0

        for u, v, _ in scored_edges:
            if nx.has_path(G, v, u):
                cycles_removed += 1
                continue
            G.add_edge(u, v)

        # Transitive reduction removes redundant shortcuts (e.g., A->C when A->B->C exists)
        G_reduced = nx.transitive_reduction(G)
        final_edges = sorted(list(G_reduced.edges()))

        return final_edges, {
            "raw_llm_edges": sorted(list(llm_edges)),
            "cycles_removed": cycles_removed,
            "transitive_removed": len(G.edges()) - len(final_edges),
        }