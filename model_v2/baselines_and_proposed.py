import time
import re
import concurrent.futures
from typing import Dict, List, Any, Tuple
import networkx as nx

from PromptNetwork import PromptNetwork
from AnswerNetwork import AnswerNetwork
from cluster_router import ClusterTelemetryRouter, CloudLLMClient


def safe_chat(client, model: str, prompt: str, temperature: float = 0.2) -> Tuple[str, float, int, bool]:
    """
    Executes an Ollama chat call safely and tracks:
    (response_text, latency_sec, total_payload_bytes, failed_flag)
    """
    t0 = time.time()
    tx_bytes = len(prompt.encode("utf-8"))
    try:
        resp = client.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            think=False,
            options={"temperature": temperature},
        )
        ans = resp["message"]["content"]
        rx_bytes = len(ans.encode("utf-8"))
        return ans, time.time() - t0, tx_bytes + rx_bytes, False
    except Exception as e:
        return f"[ERROR: {e}]", time.time() - t0, tx_bytes, True


class ExperimentMethods:
    def __init__(
        self,
        router: ClusterTelemetryRouter,
        cloud_client: CloudLLMClient,
        pmt_net: PromptNetwork,
        ans_net: AnswerNetwork,
        edge_timeout_tau: float = 8.0,
    ):
        self.router = router
        self.cloud = cloud_client
        self.pmt_net = pmt_net
        self.ans_net = ans_net
        self.tau = edge_timeout_tau

    # ------------------------------------------------------------------
    # METHOD 1: Single-Host Monolithic Baseline
    # ------------------------------------------------------------------
    def run_single_host(self, question: str, model: str = "qwen2.5:0.5b") -> Dict[str, Any]:
        t0 = time.time()
        ans, lat, comm_bytes, failed = safe_chat(self.router.clients[0], model, question)
        return {
            "method": "SingleHost",
            "answer": ans,
            "total_time": time.time() - t0,
            "decomp_time": 0.0,
            "exec_time": lat,
            "synth_time": 0.0,
            "comm_bytes": comm_bytes,
            "cloud_calls": 0,
            "num_subtasks": 1,
            "failed": failed,
        }

    # ------------------------------------------------------------------
    # METHOD 2: Edge-Cloud Adaptive Router (FrugalGPT / RouteLLM-style)
    # ------------------------------------------------------------------
    def run_edge_cloud_router(self, question: str, edge_model: str = "qwen2.5:1.5b") -> Dict[str, Any]:
        t0 = time.time()
        total_bytes = 0
        cloud_calls = 0

        # Step 1: Gate complexity & confidence estimation using lightweight gate LLM (.229)
        gate_prompt = (
            f"Evaluate if this question requires complex multi-hop reasoning or deep specialized knowledge. "
            f"Answer ONLY 'SIMPLE' or 'COMPLEX'.\nQuestion: {question}"
        )
        gate_node = 8  # .229
        gate_ans, gate_lat, gate_bytes, _ = safe_chat(self.router.clients[gate_node], "gemma3:270m", gate_prompt)
        total_bytes += gate_bytes

        route_to_cloud = "COMPLEX" in gate_ans.upper()

        if not route_to_cloud:
            # Try best available edge node
            node_idx = self.router.select_node(strategy="memory_aware")
            ans, exec_lat, exec_bytes, failed = safe_chat(self.router.clients[node_idx], edge_model, question)
            self.router.release_node(node_idx, exec_lat, failed=failed)
            total_bytes += exec_bytes

            # Fallback to cloud if edge times out or fails
            if failed or exec_lat > self.tau:
                route_to_cloud = True
        else:
            exec_lat = 0.0

        if route_to_cloud:
            cloud_calls = 1
            ans, c_lat, _ = self.cloud.chat(question)
            total_bytes += len(question.encode("utf-8")) + len(ans.encode("utf-8"))
            exec_lat += c_lat
            failed = False

        return {
            "method": "EdgeCloudRouter",
            "answer": ans,
            "total_time": time.time() - t0,
            "decomp_time": gate_lat,
            "exec_time": exec_lat,
            "synth_time": 0.0,
            "comm_bytes": total_bytes,
            "cloud_calls": cloud_calls,
            "num_subtasks": 1,
            "failed": failed,
        }

    # ------------------------------------------------------------------
    # METHOD 3: Multi-Agent Collaborative Consensus (MoA-style)
    # ------------------------------------------------------------------
    def run_multi_agent_moa(self, question: str) -> Dict[str, Any]:
        """
        Proposes full query in parallel to 4 heterogeneous worker Pi agents,
        then synthesizes a consensus response on an aggregator Pi.
        """
        t0 = time.time()
        agent_configs = [
            (0, "qwen2.5:0.5b"),
            (1, "llama3.2:1b"),
            (2, "gemma3:270m"),
            (3, "qwen2.5:1.5b"),
        ]

        total_bytes = 0
        agent_outputs = []
        failed_count = 0

        t_exec_start = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(agent_configs)) as executor:
            futures = {
                executor.submit(safe_chat, self.router.clients[idx], mdl, question): (idx, mdl)
                for idx, mdl in agent_configs
            }
            for fut in concurrent.futures.as_completed(futures):
                idx, mdl = futures[fut]
                ans, lat, b, failed = fut.result()
                total_bytes += b
                if not failed and ans.strip():
                    agent_outputs.append(f"[Agent {mdl}]: {ans.strip()}")
                else:
                    failed_count += 1
        exec_time = time.time() - t_exec_start

        # Aggregator synthesis stage on Pi .230 (index 9)
        t_synth_start = time.time()
        if not agent_outputs:
            return {
                "method": "MultiAgentMoA", "answer": "", "total_time": time.time() - t0,
                "decomp_time": 0.0, "exec_time": exec_time, "synth_time": 0.0,
                "comm_bytes": total_bytes, "cloud_calls": 0, "num_subtasks": len(agent_configs), "failed": True
            }

        agg_prompt = (
            f"Original Question: {question}\n\n"
            f"Below are independent answers from multiple AI agents. Synthesize them into ONE accurate, concise answer:\n"
            + "\n\n".join(agent_outputs)
        )
        final_ans, synth_lat, synth_bytes, synth_fail = safe_chat(
            self.router.clients[9], "qwen2.5:1.5b", agg_prompt
        )
        total_bytes += synth_bytes
        synth_time = time.time() - t_synth_start

        return {
            "method": "MultiAgentMoA",
            "answer": final_ans,
            "total_time": time.time() - t0,
            "decomp_time": 0.0,
            "exec_time": exec_time,
            "synth_time": synth_time,
            "comm_bytes": total_bytes,
            "cloud_calls": 0,
            "num_subtasks": len(agent_configs),
            "failed": synth_fail or (failed_count == len(agent_configs)),
        }

    # ------------------------------------------------------------------
    # Helper: Decompose & Build Safe DAG (shared by Method 4 & Method 5)
    # ------------------------------------------------------------------
    def _decompose_to_dag(self, question: str, max_subq: int = 5) -> Tuple[List[str], List[Tuple[str, str]], List[List[str]], float, int]:
        t0 = time.time()
        sub_questions = self.pmt_net.extract_subquestions(question, "", "")
        # Sanitize and cap sub-questions to prevent runaway splitting on tiny LLMs
        sub_questions = [q for q in sub_questions if len(q.strip()) > 5][:max_subq]
        if not sub_questions:
            sub_questions = [question]

        # Extract directional dependencies via Prompt 2 (LLM-driven)
        llm_edges = self.pmt_net.extract_dependencies(sub_questions)

        vertices = [f"q{i+1}" for i in range(len(sub_questions))]
        G = nx.DiGraph()
        G.add_nodes_from(vertices)

        for src_idx, tgt_idx in llm_edges:
            if 0 <= src_idx < len(vertices) and 0 <= tgt_idx < len(vertices) and src_idx != tgt_idx:
                u, v = vertices[src_idx], vertices[tgt_idx]
                if not nx.has_path(G, v, u):  # Enforce DAG (no cycle)
                    G.add_edge(u, v)

        # Topological layering (Kahn's generations)
        layers = [list(layer) for layer in nx.topological_generations(G)]
        dag_edges = list(G.edges())
        decomp_bytes = len(question.encode("utf-8")) + sum(len(q.encode("utf-8")) for q in sub_questions)
        return sub_questions, dag_edges, layers, time.time() - t0, decomp_bytes

    def _safe_synthesize(self, question: str, subqa_list: List[Dict]) -> Tuple[str, float, int]:
        t0 = time.time()
        if len(subqa_list) == 1:
            return subqa_list[0]["sub_a"], 0.0, 0
        try:
            # Safe wrapper around AnswerNetwork to guard against small-LLM formatting hiccups
            final_ans = self.ans_net.reorganize_answers_with_llm_and_citations(question, subqa_list)
            synth_bytes = sum(len(x["sub_a"].encode("utf-8")) for x in subqa_list) + len(final_ans.encode("utf-8"))
            return final_ans, time.time() - t0, synth_bytes
        except Exception:
            # Fallback consolidation on Pi .230
            merged_ctx = "\n".join([f"- {x['sub_q']}: {x['sub_a']}" for x in subqa_list])
            prompt = f"Question: {question}\nSynthesize these sub-answers concisely:\n{merged_ctx}"
            ans, lat, b, _ = safe_chat(self.router.clients[9], "qwen2.5:0.5b", prompt)
            return ans, time.time() - t0, b

    # ------------------------------------------------------------------
    # METHOD 4: Sequential Pipeline Execution (No Parallel DAG Grouping)
    # ------------------------------------------------------------------
    def run_sequential_pipeline(self, question: str, model: str = "qwen2.5:0.5b") -> Dict[str, Any]:
        t0 = time.time()
        sub_qs, _, _, decomp_time, total_bytes = self._decompose_to_dag(question)

        t_exec_start = time.time()
        accumulated_ctx = ""
        subqa_list = []

        # Strictly sequential execution across rotating worker nodes
        for idx, sq in enumerate(sub_qs):
            node_idx = idx % len(self.router.clients)
            prompt = sq if not accumulated_ctx else f"Context from prior steps:\n{accumulated_ctx}\n\nSub-question: {sq}"
            ans, lat, b, failed = safe_chat(self.router.clients[node_idx], model, prompt)
            total_bytes += b
            if not failed:
                accumulated_ctx += f"\n- {sq}: {ans[:250]}"
                subqa_list.append({"id": idx + 1, "sub_q": sq, "sub_a": ans})

        exec_time = time.time() - t_exec_start
        if not subqa_list:
            return {
                "method": "SequentialPipeline", "answer": "", "total_time": time.time() - t0,
                "decomp_time": decomp_time, "exec_time": exec_time, "synth_time": 0.0,
                "comm_bytes": total_bytes, "cloud_calls": 0, "num_subtasks": len(sub_qs), "failed": True
            }

        final_ans, synth_time, synth_bytes = self._safe_synthesize(question, subqa_list)
        total_bytes += synth_bytes

        return {
            "method": "SequentialPipeline",
            "answer": final_ans,
            "total_time": time.time() - t0,
            "decomp_time": decomp_time,
            "exec_time": exec_time,
            "synth_time": synth_time,
            "comm_bytes": total_bytes,
            "cloud_calls": 0,
            "num_subtasks": len(sub_qs),
            "failed": False,
        }

    # ------------------------------------------------------------------
    # METHOD 5: Proposed Resource-Aware Dynamic DAG + Hybrid Cloud Failover
    # ------------------------------------------------------------------
    def run_proposed_dynamic_dag(self, question: str, model: str = "qwen2.5:0.5b") -> Dict[str, Any]:
        t0 = time.time()
        sub_qs, dag_edges, layers, decomp_time, total_bytes = self._decompose_to_dag(question)

        # Map vertex -> prerequisite vertices
        prereqs = {f"q{i+1}": [] for i in range(len(sub_qs))}
        for u, v in dag_edges:
            prereqs[v].append(u)

        task_results: Dict[str, str] = {}
        cloud_calls = 0

        def _execute_subtask(vid: str) -> Tuple[str, str, int, int]:
            idx = int(vid[1:]) - 1
            sq = sub_qs[idx]

            # Build dependency-aware prompt from true ancestor results
            dep_ctx = "\n".join([f"- {task_results[p][:250]}" for p in prereqs[vid] if p in task_results])
            prompt = sq if not dep_ctx else f"Prerequisite facts:\n{dep_ctx}\n\nAnswer concisely: {sq}"

            # Dynamic Memory-Aware Node Selection
            node_idx = self.router.select_node(strategy="memory_aware")
            ans, lat, b, failed = safe_chat(self.router.clients[node_idx], model, prompt)
            self.router.release_node(node_idx, lat, failed=failed)

            c_calls = 0
            # Cloud-Edge Hybrid Dynamic Failover (Eqs. 3-8)
            if failed or lat > self.tau or len(ans.strip()) < 10:
                c_calls = 1
                ans, _, _ = self.cloud.chat(prompt)
                b += len(prompt.encode("utf-8")) + len(ans.encode("utf-8"))

            return vid, ans, b, c_calls

        t_exec_start = time.time()
        # Execute topological layers sequentially; tasks within each layer in parallel
        for layer in layers:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(layer)) as executor:
                futures = [executor.submit(_execute_subtask, vid) for vid in layer]
                for fut in concurrent.futures.as_completed(futures):
                    vid, ans, b, c_calls = fut.result()
                    task_results[vid] = ans
                    total_bytes += b
                    cloud_calls += c_calls
        exec_time = time.time() - t_exec_start

        subqa_list = [
            {"id": i + 1, "sub_q": sub_qs[i], "sub_a": task_results[f"q{i+1}"]}
            for i in range(len(sub_qs))
            if f"q{i+1}" in task_results and task_results[f"q{i+1}"].strip()
        ]

        if not subqa_list:
            return {
                "method": "ProposedDAG", "answer": "", "total_time": time.time() - t0,
                "decomp_time": decomp_time, "exec_time": exec_time, "synth_time": 0.0,
                "comm_bytes": total_bytes, "cloud_calls": cloud_calls, "num_subtasks": len(sub_qs), "failed": True
            }

        final_ans, synth_time, synth_bytes = self._safe_synthesize(question, subqa_list)
        total_bytes += synth_bytes

        return {
            "method": "ProposedDAG",
            "answer": final_ans,
            "total_time": time.time() - t0,
            "decomp_time": decomp_time,
            "exec_time": exec_time,
            "synth_time": synth_time,
            "comm_bytes": total_bytes,
            "cloud_calls": cloud_calls,
            "num_subtasks": len(sub_qs),
            "failed": False,
        }