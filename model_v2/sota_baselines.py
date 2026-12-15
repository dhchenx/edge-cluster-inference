# ollama/model_v2/sota_baselines.py
import time
import urllib.request
import json
import threading
import concurrent.futures
from typing import Dict, Any, List, Tuple
import networkx as nx
from sentence_transformers import util

from cluster_router import ClusterTelemetryRouter, CloudLLMClient
from revised_prompt_network import RevisedPromptNetwork
from ablation_core import ContextAwareTask, AblationLLMNetwork
from reliability_suite import FastAnswerNetwork


class SOTABenchmarkEngine:
    """
    Implements PipeLLM, EdgeLLM, ExeGPT, SingleHost, and Proposed_DynamicDAG
    on the identical 10-worker Raspberry Pi 5 Ollama cluster.
    """

    def __init__(
        self,
        router: ClusterTelemetryRouter,
        cloud: CloudLLMClient,
        edge_model: str = "qwen2.5:0.5b",
        draft_model: str = "gemma3:270m",
        target_model: str = "qwen2.5:1.5b",
        slo_sec: float = 15.0,
    ):
        self.router = router
        self.cloud = cloud
        self.edge_model = edge_model
        self.draft_model = draft_model
        self.target_model = self._resolve_target_model(target_model)
        self.slo_sec = slo_sec

        self.pmt_net = RevisedPromptNetwork(model=edge_model)
        self.llm_net = AblationLLMNetwork()
        self.ans_net = FastAnswerNetwork()

        # Locks to keep controller gate/synthesizer thread-safe under bursty concurrency
        self.gate_lock = threading.Lock()
        self.synth_lock = threading.Lock()

        # PipeLLM stage locks (4 pipeline stages on nodes 0..3)
        self.pipe_stage_locks = [threading.Lock() for _ in range(4)]

        # ExeGPT workload-aware per-node estimated execution backlog (seconds)
        self.exegpt_lock = threading.Lock()
        self.exegpt_backlog = {i: 0.0 for i in range(len(self.router.clients))}

    def _resolve_target_model(self, preferred: str) -> str:
        """Checks Ollama /api/tags on node 9 (.230) and falls back safely if 1.5b is absent."""
        try:
            url = f"{self.router.hosts[9]}/api/tags"
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                models = [m["name"] for m in json.loads(resp.read().decode("utf-8")).get("models", [])]
            if any(preferred in m for m in models):
                return preferred
            for alt in ["llama3.2:1b", "qwen2.5:0.5b"]:
                if any(alt in m for m in models):
                    print(f"[Info] '{preferred}' not found on .230; EdgeLLM target using '{alt}'.")
                    return alt
        except Exception:
            pass
        return self.edge_model

    def _safe_ollama_call(
        self, node_idx: int, model: str, prompt: str, num_predict: int = 120, temp: float = 0.2
    ) -> Tuple[str, float, int, bool]:
        t0 = time.time()
        tx_bytes = len(prompt.encode("utf-8"))
        try:
            resp = self.router.clients[node_idx].chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                think=False,
                keep_alive="30m",
                options={"temperature": temp, "num_predict": num_predict},
            )
            ans = resp["message"]["content"]
            rx_bytes = len(ans.encode("utf-8"))
            return ans, time.time() - t0, tx_bytes + rx_bytes, False
        except Exception as e:
            return f"[ERR: {e}]", time.time() - t0, tx_bytes, True

    # ==================================================================
    # Baseline 0: SingleHost Monolithic Execution (on .221)
    # ==================================================================
    def run_single_host(self, question: str, context: str = "") -> Dict[str, Any]:
        t0 = time.time()
        prompt = question if not context else f"Context:\n{context[:800]}\n\nQuestion: {question}"
        ans, _, comm_b, failed = self._safe_ollama_call(0, self.edge_model, prompt, num_predict=140)
        return {
            "method": "SingleHost",
            "answer": "" if failed else ans,
            "latency": time.time() - t0,
            "comm_bytes": comm_b,
            "cloud_calls": 0,
            "failed": failed or not bool(ans.strip()),
        }

    # ==================================================================
    # SOTA 1: PipeLLM (Pipeline Parallelism + Sequence Slicing)
    # ==================================================================
    def run_pipellm(self, question: str, context: str = "", num_slices: int = 3) -> Dict[str, Any]:
        """
        Models PipeLLM (Ma et al., SIGCOMM'23):
        Partitions inference across 4 sequential Pi stages (nodes 0..3) with
        sequence micro-slicing (M=3). Slices advance concurrently in a GPipe-style
        pipeline, incurring intermediate FP16 activation transfer overhead over GbE.
        """
        t0 = time.time()
        full_prompt = question if not context else f"Context:\n{context[:800]}\n\nQuestion: {question}"
        words = full_prompt.split()
        chunk_size = max(1, len(words) // num_slices)
        slices = [" ".join(words[i * chunk_size:(i + 1) * chunk_size]) for i in range(num_slices - 1)]
        slices.append(" ".join(words[(num_slices - 1) * chunk_size:]))

        # Hidden-state activation size per stage handoff: seq_slice(64) * hidden_dim(896) * 2B (FP16)
        act_tensor_bytes = 64 * 896 * 2
        gbe_bandwidth_bps = 110 * 1024 * 1024  # ~110 MB/s realistic Gigabit Ethernet payload rate

        stage_outputs = {}
        total_comm_bytes = len(full_prompt.encode("utf-8"))
        comm_lock = threading.Lock()
        any_failed = False

        def _process_micro_slice(slice_idx: int, slice_text: str):
            nonlocal total_comm_bytes, any_failed
            intermediate = slice_text
            for stage in range(4):
                with self.pipe_stage_locks[stage]:
                    # Emulate inter-stage activation transfer latency & byte cost
                    if stage > 0:
                        time.sleep(act_tensor_bytes / gbe_bandwidth_bps)
                        with comm_lock:
                            total_comm_bytes += act_tensor_bytes

                    stage_prompt = (
                        f"Pipeline Stage {stage+1}/4 | Query: {question}\n"
                        f"Input Slice {slice_idx+1}: {intermediate[:350]}\n"
                        f"{'Produce concise final partial answer:' if stage == 3 else 'Extract key intermediate facts concisely:'}"
                    )
                    ans, _, b, fail = self._safe_ollama_call(
                        stage, self.edge_model, stage_prompt, num_predict=45
                    )
                    with comm_lock:
                        total_comm_bytes += b
                    if fail:
                        any_failed = True
                        return
                    intermediate = ans
            stage_outputs[slice_idx] = intermediate

        with concurrent.futures.ThreadPoolExecutor(max_workers=num_slices) as ex:
            futs = [ex.submit(_process_micro_slice, i, s) for i, s in enumerate(slices)]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

        if not stage_outputs:
            return {
                "method": "PipeLLM", "answer": "", "latency": time.time() - t0,
                "comm_bytes": total_comm_bytes, "cloud_calls": 0, "failed": True,
            }

        # Combine final micro-slice outputs
        merged = " ".join(stage_outputs[i] for i in sorted(stage_outputs.keys()))
        return {
            "method": "PipeLLM",
            "answer": merged,
            "latency": time.time() - t0,
            "comm_bytes": total_comm_bytes,
            "cloud_calls": 0,
            "failed": any_failed and not bool(merged.strip()),
        }

    # ==================================================================
    # SOTA 2: EdgeLLM (Speculative Draft + Adaptive Fallback Verification)
    # ==================================================================
    def run_edgellm(self, question: str, context: str = "", conf_threshold: float = 0.52) -> Dict[str, Any]:
        """
        Models EdgeLLM (Xu et al., IEEE TMC'25):
        Generates a fast draft response using a lightweight memory-resident draft
        model (gemma3:270m), evaluates semantic alignment / draft certainty, and
        invokes adaptive fallback verification on a larger target model when low.
        """
        t0 = time.time()
        prompt = question if not context else f"Context:\n{context[:800]}\n\nQuestion: {question}"
        total_comm = 0
        cloud_calls = 0

        # Step 1: Draft on an available edge Pi using fast draft model
        draft_node = self.router.select_node("latency_aware", candidate_indices=[0, 1, 2, 3, 4])
        draft_ans, d_lat, d_bytes, d_fail = self._safe_ollama_call(
            draft_node, self.draft_model, prompt, num_predict=110
        )
        self.router.release_node(draft_node, d_lat, failed=d_fail)
        total_comm += d_bytes

        # Step 2: Self-adaptive draft verification score (semantic relevance + completeness)
        need_fallback = d_fail or len(draft_ans.split()) < 8
        if not need_fallback:
            embs = self.pmt_net.semantic_model.encode([question, draft_ans], convert_to_tensor=True)
            conf = float(util.cos_sim(embs[0], embs[1])[0][0])
            if conf < conf_threshold or d_lat > self.slo_sec * 0.6:
                need_fallback = True

        final_ans = draft_ans
        failed = d_fail

        # Step 3: Adaptive fallback verification on target LLM / Cloud
        if need_fallback:
            verify_prompt = (
                f"Verify and refine the draft answer for accuracy and completeness.\n"
                f"Question: {prompt}\nDraft: {draft_ans}\nVerified Answer:"
            )
            t_ans, t_lat, t_bytes, t_fail = self._safe_ollama_call(
                9, self.target_model, verify_prompt, num_predict=140
            )
            total_comm += t_bytes
            if t_fail or t_lat > self.slo_sec:
                cloud_calls = 1
                final_ans, _, _ = self.cloud.chat(prompt)
                total_comm += len(prompt.encode("utf-8")) + len(final_ans.encode("utf-8"))
                failed = final_ans.startswith("[CLOUD_API_ERROR") or final_ans.startswith("[SIM_CLOUD_ERROR")
            else:
                final_ans = t_ans
                failed = False

        return {
            "method": "EdgeLLM",
            "answer": final_ans,
            "latency": time.time() - t0,
            "comm_bytes": total_comm,
            "cloud_calls": cloud_calls,
            "failed": failed or not bool(final_ans.strip()),
        }

    # ==================================================================
    # SOTA 3: ExeGPT (Constraint-Aware Workload-Aware Scheduling)
    # ==================================================================
    def run_exegpt(self, question: str, context: str = "") -> Dict[str, Any]:
        """
        Models ExeGPT (Oh et al., ASPLOS'24):
        Schedules monolithic (un-decomposed) queries across distributed nodes using
        sequence-length-aware Workload-Aware Allocation under latency constraint T_SLO.
        """
        t0 = time.time()
        prompt = question if not context else f"Context:\n{context[:800]}\n\nQuestion: {question}"
        in_tokens = len(prompt.split()) * 1.35

        # Predict execution time from calibrated linear sequence model: T_est = 1.2 + 0.03 * tokens
        est_exec_s = 1.2 + 0.03 * (in_tokens + 120)
        # Constrain max_tokens dynamically if SLO is tight
        budget_tokens = 140 if est_exec_s <= self.slo_sec else 90

        # Workload-Aware Allocation: pick node with minimum cumulative estimated backlog
        with self.exegpt_lock:
            node_idx = min(self.exegpt_backlog.keys(), key=lambda i: self.exegpt_backlog[i])
            self.exegpt_backlog[node_idx] += est_exec_s

        ans, lat, comm_b, failed = self._safe_ollama_call(
            node_idx, self.edge_model, prompt, num_predict=budget_tokens
        )

        with self.exegpt_lock:
            self.exegpt_backlog[node_idx] = max(0.0, self.exegpt_backlog[node_idx] - est_exec_s)

        return {
            "method": "ExeGPT",
            "answer": "" if failed else ans,
            "latency": time.time() - t0,
            "comm_bytes": comm_b,
            "cloud_calls": 0,
            "failed": failed or not bool(ans.strip()),
        }

    # ==================================================================
    # Proposed: Prompt Decomposition + Revised DAG + Dynamic Routing
    # ==================================================================
    def run_proposed_dag(self, question: str, context: str = "") -> Dict[str, Any]:
        t0 = time.time()
        comm_bytes = len(question.encode("utf-8")) + len(context.encode("utf-8"))

        # 1. Complexity-Gated Bypass：简单单跳短问句直接动态路由单节点执行，避免无意义拆解
        words = question.split()
        is_complex = (
            len(context) > 150
            or len(words) >= 13
            or any(kw in question.lower() for kw in (" and ", "compare", "difference", "why ", "how "))
        )
        if not is_complex:
            node_idx = self.router.select_node("memory_aware")
            ans, lat, b, failed = self._safe_ollama_call(node_idx, self.edge_model, question, num_predict=110)
            self.router.release_node(node_idx, lat, failed=failed)
            return {
                "method": "Proposed_DynamicDAG",
                "answer": "" if failed else ans,
                "latency": time.time() - t0,
                "comm_bytes": comm_bytes + b,
                "cloud_calls": 0,
                "failed": failed or not bool(ans.strip()),
            }

        # 2. 无锁分布式门控拆解：选择当前最空闲节点执行 Prompt 1
        gate_node = self.router.select_node("latency_aware")
        sub_prompt = (
            f'Break down this question into 2-3 short independent sub-questions.\n'
            f'Question: "{question}"\nContext: "{context[:400]}"\nOutput ONLY a numbered list:'
        )
        gate_out, g_lat, g_b, g_fail = self._safe_ollama_call(gate_node, self.edge_model, sub_prompt, num_predict=80, temp=0.0)
        self.router.release_node(gate_node, g_lat, failed=g_fail)
        comm_bytes += g_b

        import re
        sub_qs = [re.sub(r"^\d+\.\s*", "", q.strip(" .")) for q in gate_out.splitlines() if len(q.strip()) > 6][:3]
        if not sub_qs:
            sub_qs = [question]

        # 3. 轻量级快速依赖识别 + Kahn 并行层
        edges, _ = self.pmt_net.infer_dependencies_revised_alg1(sub_qs, dep_threshold=0.50)
        n = len(sub_qs)
        G = nx.DiGraph()
        G.add_nodes_from(range(n))
        G.add_edges_from(edges)
        layers = [list(layer) for layer in nx.topological_generations(G)]

        prereqs = {f"q{i+1}": [] for i in range(n)}
        for u, v in edges:
            prereqs[f"q{v+1}"].append(f"q{u+1}")

        task_groups = []
        for layer in layers:
            tg = []
            for idx in layer:
                vid = f"q{idx+1}"
                node_idx = self.router.select_node("memory_aware")
                sq_prompt = sub_qs[idx] if not context else f"Context:\n{context[:500]}\n\nSub-question: {sub_qs[idx]}"
                tg.append(
                    ContextAwareTask(
                        task_id=vid,
                        client=self.router.clients[node_idx],
                        model=self.edge_model,
                        input=sq_prompt,
                        data={},
                        prereq_ids=prereqs[vid],
                        node_idx=node_idx,
                        router=self.router,
                    )
                )
            task_groups.append(tg)

        results = self.llm_net.execute_groups_ablation(task_groups, parallel=True)
        subqa_list = []
        for i in range(n):
            r = results.get(f"q{i+1}", {})
            comm_bytes += r.get("comm_bytes", 0)
            out = r.get("output", "").strip()
            if out:
                subqa_list.append({"id": i + 1, "sub_q": sub_qs[i], "sub_a": out})

        # 4. 无锁分布式融合：在空闲节点上做最终合并
        cloud_calls = 0
        if not subqa_list:
            cloud_calls = 1
            final_ans, _, _ = self.cloud.chat(question)
        elif len(subqa_list) == 1:
            final_ans = subqa_list[0]["sub_a"]
        else:
            synth_node = self.router.select_node("latency_aware")
            pts = "\n".join(f"- {x['sub_a'][:180]}" for x in subqa_list)
            s_prompt = f"Question: {question}\nMerge these facts concisely into ONE accurate answer:\n{pts}"
            final_ans, s_lat, s_b, s_fail = self._safe_ollama_call(synth_node, self.edge_model, s_prompt, num_predict=110)
            self.router.release_node(synth_node, s_lat, failed=s_fail)
            comm_bytes += s_b
            if s_fail or not final_ans.strip():
                final_ans = " ".join(x["sub_a"] for x in subqa_list)

        return {
            "method": "Proposed_DynamicDAG",
            "answer": final_ans,
            "latency": time.time() - t0,
            "comm_bytes": comm_bytes,
            "cloud_calls": cloud_calls,
            "failed": not bool(final_ans.strip()),
        }