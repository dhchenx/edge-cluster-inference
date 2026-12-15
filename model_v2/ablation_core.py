import time
import random
import threading
import concurrent.futures
from collections import defaultdict, deque
from typing import List, Dict, Any, Tuple
import numpy as np

from LLMNetwork import LLMNetwork, Task
from PromptNetwork import PromptNetwork
from AnswerNetwork import AnswerNetwork
from AnswerNetworkSim import AnswerNetworkSim
from cluster_router import ClusterTelemetryRouter


# ----------------------------------------------------------------------
# 1. Safe Subclasses of Your Existing Modules
# ----------------------------------------------------------------------
class ContextAwareTask(Task):
    """Extends Task to inject prerequisite sub-answers and track bytes/memory."""
    def __init__(self, task_id: str, client, model: str, input: str, data: dict,
                 prereq_ids: List[str], node_idx: int, router: ClusterTelemetryRouter = None):
        super().__init__(task_id, client, model, input, data)
        self.prereq_ids = prereq_ids
        self.node_idx = node_idx
        self.router = router

    def run(self, previous_results: Dict[str, Any]) -> Any:
        start_time = time.time()

        # Inject outputs from actual DAG prerequisites
        dep_snippets = []
        for pid in self.prereq_ids:
            if pid in previous_results and previous_results[pid].get("output"):
                dep_snippets.append(f"- [{pid}]: {previous_results[pid]['output'][:250]}")

        final_prompt = self.input
        if dep_snippets:
            final_prompt = (
                "Context from prerequisite sub-questions:\n"
                + "\n".join(dep_snippets)
                + f"\n\nCurrent Sub-question: {self.input}"
            )

        tx_bytes = len(final_prompt.encode("utf-8"))
        failed = False
        answer = ""
        try:
            response = self.client.chat(
                model=self.model,
                messages=[{"role": "user", "content": final_prompt}],
                think=False,
                options={"temperature": 0.2},
            )
            answer = response["message"]["content"]
        except Exception as e:
            failed = True
            answer = ""
            print(f"[ERROR] Task {self.task_id} on node {self.node_idx}: {e}")

        time_cost = time.time() - start_time
        rx_bytes = len(answer.encode("utf-8"))

        if self.router is not None:
            self.router.release_node(self.node_idx, time_cost, failed=failed)

        return {
            "task_id": self.task_id,
            "node_idx": self.node_idx,
            "model": self.model,
            "input": self.input,
            "output": answer,
            "time_cost": round(time_cost, 3),
            "comm_bytes": tx_bytes + rx_bytes,
            "failed": failed,
        }


class AblationLLMNetwork(LLMNetwork):
    """Extends LLMNetwork to support both Parallel DAG and Sequential Chain execution."""
    def execute_groups_ablation(self, groups: List[List[ContextAwareTask]], parallel: bool = True) -> Dict[str, Any]:
        all_results = {}
        max_workers = 10 if parallel else 1

        for group in groups:
            if parallel and len(group) > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                    future_to_task = {
                        executor.submit(self.execute_task_group, task, all_results): task
                        for task in group
                    }
                    for fut in concurrent.futures.as_completed(future_to_task):
                        try:
                            task_id, res = fut.result()
                            all_results[task_id] = res
                        except Exception as e:
                            t = future_to_task[fut]
                            all_results[t.task_id] = {"output": "", "time_cost": 0.0, "comm_bytes": 0, "failed": True}
            else:
                # Strictly sequential execution
                for task in group:
                    task_id, res = self.execute_task_group(task, all_results)
                    all_results[task_id] = res

        return all_results


class SafeAnswerNetwork(AnswerNetwork):
    """Fixes single-chunk clustering edge case and LLM index-out-of-bounds bugs in AnswerNetwork."""
    def cluster_chunks(self, embeddings, threshold=0.35):
        if hasattr(embeddings, "cpu"):
            embeddings = embeddings.cpu().numpy()
        if len(embeddings) <= 1:
            return np.zeros(len(embeddings), dtype=int)
        return super().cluster_chunks(embeddings, threshold=threshold)

    def order_clusters(self, original_question, cluster_summaries, model="gpt-4o"):
        n = len(cluster_summaries)
        if n <= 1:
            return list(range(n))
        try:
            raw_order = super().order_clusters(original_question, cluster_summaries, model=model)
        except Exception:
            raw_order = []

        valid, seen = [], set()
        for idx in raw_order:
            if 0 <= idx < n and idx not in seen:
                valid.append(idx)
                seen.add(idx)
        for idx in range(n):
            if idx not in seen:
                valid.append(idx)
        return valid


# ----------------------------------------------------------------------
# 2. Headless DAG Helper (mirrors your filter_aov_edges_ultrafast)
# ----------------------------------------------------------------------
def filter_aov_edges_ultrafast(vertices, edges, threshold):
    edges = [e for e in edges if e[2] >= threshold]
    edges.sort(key=lambda x: -x[2])

    graph = defaultdict(list)
    final_edges = []
    pos_map = {node: idx for idx, node in enumerate(vertices)}

    for u, v, sim in edges:
        if pos_map[v] < pos_map[u]:
            continue
        graph[u].append(v)
        final_edges.append((u, v, sim))
        queue = deque([v])
        while queue:
            node = queue.popleft()
            for neigh in graph[node]:
                if pos_map[neigh] <= pos_map[node]:
                    pos_map[neigh] = pos_map[node] + 1
                    queue.append(neigh)

    # Kahn topological layers
    in_deg = {v: 0 for v in vertices}
    for u, v, _ in final_edges:
        in_deg[v] += 1
    q = deque([v for v in vertices if in_deg[v] == 0])
    groups = []
    while q:
        layer = []
        for _ in range(len(q)):
            node = q.popleft()
            layer.append(node)
            for neigh in graph[node]:
                in_deg[neigh] -= 1
                if in_deg[neigh] == 0:
                    q.append(neigh)
        groups.append(layer)
    return final_edges, groups


# ----------------------------------------------------------------------
# 3. Unified Ablation Pipeline Runner
# ----------------------------------------------------------------------
class AblationEngine:
    def __init__(self, router: ClusterTelemetryRouter, host_ids: List[str]):
        self.router = router
        self.llm_net = AblationLLMNetwork()
        self.pmt_net = PromptNetwork()
        self.ans_net = SafeAnswerNetwork()
        self.ans_sim_net = AnswerNetworkSim()
        self.pmt_lock = threading.Lock()
        self.ans_lock = threading.Lock()

    def _sample_cluster_memory_mb(self) -> float:
        """Samples total active model RAM across all 10 worker Pis."""
        self.router.refresh_cluster_status()
        alive_mems = [m for i, m in self.router.node_loaded_mem_mb.items() if self.router.node_alive.get(i, False)]
        return float(sum(alive_mems))

    def run_variant(self, question: str, variant: str, worker_model: str = "qwen2.5:0.5b") -> Dict[str, Any]:
        """
        Executes one of the 6 ablation configurations:
        - Full_Proposed
        - Abl_wo_PromptDecomp
        - Abl_wo_MemoryRouting
        - Abl_wo_ParallelDAG
        - Abl_wo_CollabAgg
        - Abl_wo_LLMDistill
        """
        t_start = time.time()
        comm_bytes = 0
        mem_samples = []

        # --------------------------------------------------------------
        # Variant: Abl_wo_PromptDecomp (Monolithic Input, Memory Routing)
        # --------------------------------------------------------------
        if variant == "Abl_wo_PromptDecomp":
            node_idx = self.router.select_node(strategy="memory_aware")
            task = ContextAwareTask("q1", self.router.clients[node_idx], worker_model, question, {}, [], node_idx, self.router)
            res = task.run({})
            mem_samples.append(self._sample_cluster_memory_mb())
            return {
                "variant": variant,
                "answer": res["output"],
                "total_time": time.time() - t_start,
                "decomp_time": 0.0,
                "exec_time": res["time_cost"],
                "synth_time": 0.0,
                "comm_bytes": res["comm_bytes"],
                "avg_cluster_mem_mb": np.mean(mem_samples),
                "peak_cluster_mem_mb": np.max(mem_samples),
                "num_subtasks": 1,
                "sub_answers_word_count": len(res["output"].split()),
                "failed": res["failed"] or not bool(res["output"].strip()),
            }

        # --------------------------------------------------------------
        # Step 1 & 2: Prompt Decomposition & DAG Construction
        # --------------------------------------------------------------
        t_decomp_0 = time.time()
        with self.pmt_lock:
            sub_questions = self.pmt_net.extract_subquestions(question, "", "")
            sub_questions = [q for q in sub_questions if len(q.strip()) > 5][:5]
            if not sub_questions:
                sub_questions = [question]

            embs = self.pmt_net.get_embeddings(sub_questions)
            sim_mat = self.pmt_net.compute_similarity(embs)
            _, edge_sims = self.pmt_net.infer_dependencies(sub_questions, sim_mat, threshold=0.6)

        t_vertices = [f"q{i+1}" for i in range(len(sub_questions))]
        t_edge_sims = [(t_vertices[e[0]], t_vertices[e[1]], float(e[2])) for e in edge_sims]
        t_edges, exec_groups = filter_aov_edges_ultrafast(t_vertices, t_edge_sims, threshold=0.8)
        decomp_time = time.time() - t_decomp_0
        comm_bytes += len(question.encode("utf-8")) + sum(len(q.encode("utf-8")) for q in sub_questions)

        prereqs = {v: [] for v in t_vertices}
        for u, v, _ in t_edges:
            prereqs[v].append(u)

        # --------------------------------------------------------------
        # Step 3: Routing & Execution (Parallel vs Sequential, Memory vs Random)
        # --------------------------------------------------------------
        t_exec_0 = time.time()
        use_memory_routing = (variant != "Abl_wo_MemoryRouting")
        use_parallel = (variant != "Abl_wo_ParallelDAG")

        task_groups = []
        for group in exec_groups:
            tg = []
            for vid in group:
                idx = int(vid[1:]) - 1
                if use_memory_routing:
                    node_idx = self.router.select_node(strategy="memory_aware")
                else:
                    node_idx = random.randint(0, len(self.router.clients) - 1)

                t = ContextAwareTask(
                    task_id=vid,
                    client=self.router.clients[node_idx],
                    model=worker_model,
                    input=sub_questions[idx],
                    data={},
                    prereq_ids=prereqs[vid],
                    node_idx=node_idx,
                    router=self.router if use_memory_routing else None,
                )
                tg.append(t)
            task_groups.append(tg)

        # If sequential ablation, flatten groups into 1 task per group
        if not use_parallel:
            task_groups = [[t] for grp in task_groups for t in grp]

        mem_samples.append(self._sample_cluster_memory_mb())
        results = self.llm_net.execute_groups_ablation(task_groups, parallel=use_parallel)
        mem_samples.append(self._sample_cluster_memory_mb())
        exec_time = time.time() - t_exec_0

        subqa_list = []
        total_sub_words = 0
        for idx, q in enumerate(sub_questions):
            vid = f"q{idx+1}"
            r = results.get(vid, {})
            comm_bytes += r.get("comm_bytes", 0)
            ans = r.get("output", "").strip()
            if ans:
                total_sub_words += len(ans.split())
                subqa_list.append({"id": idx + 1, "sub_q": q, "sub_a": ans})

        if not subqa_list:
            return {
                "variant": variant, "answer": "", "total_time": time.time() - t_start,
                "decomp_time": decomp_time, "exec_time": exec_time, "synth_time": 0.0,
                "comm_bytes": comm_bytes,
                "avg_cluster_mem_mb": float(np.mean(mem_samples)),
                "peak_cluster_mem_mb": float(np.max(mem_samples)),
                "num_subtasks": len(sub_questions), "sub_answers_word_count": 0, "failed": True,
            }

        # --------------------------------------------------------------
        # Step 4: Collaborative Aggregation / Distillation Ablation
        # --------------------------------------------------------------
        t_synth_0 = time.time()
        if variant == "Abl_wo_CollabAgg":
            # Naive concatenation (no clustering, no deduplication, no ordering)
            final_answer = "\n".join([f"{x['sub_q']}: {x['sub_a']}" for x in subqa_list])
        elif variant == "Abl_wo_LLMDistill":
            # Pure TF-IDF heuristic clustering without Meta-LLM distillation
            final_answer, _ = self.ans_sim_net.reorganize_answers(question, subqa_list)
        else:
            # Full AnswerNetwork: embedding clustering + LLM citation merge + logical ordering + final distillation
            with self.ans_lock:
                try:
                    final_answer = self.ans_net.reorganize_answers_with_llm_and_citations(question, subqa_list)
                except Exception:
                    final_answer = "\n".join([x["sub_a"] for x in subqa_list])

        synth_time = time.time() - t_synth_0
        comm_bytes += len(final_answer.encode("utf-8"))

        return {
            "variant": variant,
            "answer": final_answer,
            "total_time": time.time() - t_start,
            "decomp_time": decomp_time,
            "exec_time": exec_time,
            "synth_time": synth_time,
            "comm_bytes": comm_bytes,
            "avg_cluster_mem_mb": float(np.mean(mem_samples)),
            "peak_cluster_mem_mb": float(np.max(mem_samples)),
            "num_subtasks": len(sub_questions),
            "sub_answers_word_count": total_sub_words,
            "failed": not bool(final_answer.strip()),
        }