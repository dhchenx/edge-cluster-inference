# ollama/model_v2/eq10_policy_router.py
import time
import json
import urllib.request
import threading
import concurrent.futures
from typing import Dict, List, Tuple, Any, Set
import numpy as np
import networkx as nx
from ollama import Client
from cluster_router import ClusterTelemetryRouter, CloudLLMClient
from reliability_suite import ClusterEnergyMonitor, FastPromptNetwork, FastAnswerNetwork
from ablation_core import filter_aov_edges_ultrafast


class ClusterCrashError(RuntimeError):
    """Raised when Ollama fails across too many cluster nodes to continue safely."""
    pass


class Eq10MultiObjectiveRouter(ClusterTelemetryRouter):
    def __init__(self, host_ids: List[str], cloud_client: CloudLLMClient):
        super().__init__(host_ids, request_timeout=120.0)
        self.cloud = cloud_client

        self.bounds = {
            "loss": (0.05, 0.40),
            "comm_kb": (0.50, 8.00),
            "energy_j": (5.0, 80.0),
            "latency_s": (1.0, 15.0),
        }

        self.tier_priors = {}
        self.cloud_healthy = True
        self._last_probe = 0.0

        # 运行时健康状态与故障隔离
        self.quarantined_nodes: Set[int] = set()
        self.consec_failures: Dict[int, int] = {i: 0 for i in range(len(self.hosts))}
        self.verified_node_models: Dict[int, Set[str]] = {i: set() for i in range(len(self.hosts))}

        self.reset_priors()
        self.preflight_verify_cluster()

    def reset_priors(self):
        self.tier_priors = {
            "gemma3:270m":  {"loss": 0.34, "comm_kb": 0.6, "energy_j": 10.0, "latency_s": 1.8},
            "qwen2.5:0.5b": {"loss": 0.22, "comm_kb": 0.8, "energy_j": 25.0, "latency_s": 3.8},
            "heavy_edge":   {"loss": 0.14, "comm_kb": 1.0, "energy_j": 60.0, "latency_s": 10.0},
            "cloud":        {"loss": 0.08, "comm_kb": 7.5, "energy_j": 35.0, "latency_s": 6.5},
        }
        # 仅在启动预检确认云端可用时开启
        self.cloud_healthy = getattr(self, "_cloud_startup_ok", True)

    def preflight_verify_cluster(self):
        """
        启动前对 10 台树莓派的 Ollama 进行真实 1-token 推理测试（不只是查 /api/tags），
        确保模型真正可加载且 Ollama runner 进程正常；同时检测 Cloud API 可用性。
        """
        print("\n=== [Pre-flight Check] Verifying Ollama Inference on All Worker Pis ===")
        candidate_models = ["qwen2.5:0.5b", "gemma3:270m", "qwen2.5:1.5b", "llama3.2:1b"]

        for idx, host in enumerate(self.hosts):
            try:
                with urllib.request.urlopen(f"{host}/api/tags", timeout=2.0) as resp:
                    tags = [m["name"] for m in json.loads(resp.read().decode("utf-8")).get("models", [])]
            except Exception as e:
                print(f"  🚨 [OLLAMA UNREACHABLE] Node {idx} ({host}): {e}")
                self.quarantined_nodes.add(idx)
                continue

            # 逐一验证该节点上存在的模型是否能真正完成 chat 推理
            for mdl in candidate_models:
                if not any(mdl in t for t in tags):
                    continue
                # 为了防止 .229(门控) 和 .230(融合) 过载崩溃，不在这两台机器上测试 heavy 大模型
                if idx in (8, 9) and mdl in ("qwen2.5:1.5b", "llama3.2:1b"):
                    continue
                try:
                    resp = self.clients[idx].chat(
                        model=mdl,
                        messages=[{"role": "user", "content": "OK"}],
                        think=False,
                        keep_alive="2m",
                        options={"num_predict": 3},
                    )
                    if resp["message"]["content"].strip():
                        self.verified_node_models[idx].add(mdl)
                except Exception as e:
                    print(f"  ⚠️ [MODEL INFER FAIL] Node {idx} ({host}) model={mdl}: {e}")

            if not self.verified_node_models[idx]:
                print(f"  🚨 [OLLAMA FAILURE] Node {idx} ({host}) passed /api/tags but FAILED all inference calls!")
                self.quarantined_nodes.add(idx)
            else:
                print(f"  ✅ Node {idx} ({host}) ready -> {sorted(self.verified_node_models[idx])}")

        healthy_cnt = len(self.hosts) - len(self.quarantined_nodes)
        if healthy_cnt < 2:
            raise ClusterCrashError(
                f"Only {healthy_cnt}/10 Ollama worker nodes are healthy! "
                f"Run: ansible -i myhosts.yaml nodes -b -m shell -a 'systemctl restart ollama'"
            )

        # 检测 Cloud API 是否真实可用
        if self.cloud.use_real_api:
            ans, _, _ = self.cloud.chat("Reply OK.")
            if "_ERROR:" in ans or not ans.strip():
                print(f"  ⚠️ [CLOUD API ALERT] Cloud API failed ({ans[:120]}). Disabling external cloud tier and falling back to local edge tiers.")
                self._cloud_startup_ok = False
                self.cloud_healthy = False
            else:
                print(f"  ✅ Cloud API ({self.cloud.model}) verified.")
                self._cloud_startup_ok = True
                self.cloud_healthy = True
        else:
            # 无真实 API Key 时禁用外部云端，专注本地 3 层级模型（270m / 0.5b / heavy_edge）权衡
            print("  ℹ️ [Info] No valid external Cloud API key provided; testing local 3-tier edge trade-offs (270m / 0.5b / heavy).")
            self._cloud_startup_ok = False
            self.cloud_healthy = False

    def _pick_heavy_model(self, node_idx: int) -> str:
        verified = self.verified_node_models.get(node_idx, set())
        for candidate in ["llama3.2:1b", "qwen2.5:1.5b"]:
            if candidate in verified:
                return candidate
        return ""

    def _norm(self, val: float, key: str) -> float:
        lo, hi = self.bounds[key]
        return float(np.clip((val - lo) / (hi - lo + 1e-8), 0.0, 1.5))

    def select_action_eq10(
        self, lam_l: float, lam_E: float, lam_tau: float, prompt_len_bytes: int
    ) -> Tuple[str, int, str]:
        now = time.time()
        if now - self._last_probe > 1.5:
            self.refresh_cluster_status()
            self._last_probe = now

        with self.lock:
            alive_nodes = [
                i for i in range(len(self.hosts))
                if self.node_alive.get(i, False)
                and i not in self.quarantined_nodes
                and self.verified_node_models.get(i)
            ]
            if not alive_nodes:
                print("  ⏳ [RECOVERY WAIT] All nodes busy/restarting. Waiting 6s and re-probing Ollama...")
                # 释放锁后等待 6 秒重新全量探活
                pass

            if not alive_nodes:
                time.sleep(6.0)
                self.refresh_cluster_status()
                with self.lock:
                    # 若节点已恢复在线，则解除瞬断造成的临时隔离
                    for i in range(len(self.hosts)):
                        if self.node_alive.get(i, False) and self.verified_node_models.get(i):
                            self.quarantined_nodes.discard(i)
                            self.consec_failures[i] = 0
                    alive_nodes = [
                        i for i in range(len(self.hosts))
                        if self.node_alive.get(i, False)
                        and i not in self.quarantined_nodes
                        and self.verified_node_models.get(i)
                    ]
                    if not alive_nodes:
                        raise ClusterCrashError(
                            "🚨 CRITICAL: All Ollama worker nodes failed after 6s recovery wait!"
                        )

            best_score = float("inf")
            best_action = None

            for n_idx in alive_nodes:
                q_depth = self.active_tasks[n_idx]
                mem_gb = self.node_loaded_mem_mb[n_idx] / 1024.0
                verified = self.verified_node_models[n_idx]

                tiers_on_node = []
                if "qwen2.5:0.5b" in verified:
                    tiers_on_node.append(("qwen2.5:0.5b", "qwen2.5:0.5b"))
                if "gemma3:270m" in verified:
                    tiers_on_node.append(("gemma3:270m", "gemma3:270m"))
                heavy_mdl = self._pick_heavy_model(n_idx)
                if heavy_mdl:
                    tiers_on_node.append(("heavy_edge", heavy_mdl))

                for tier_key, mdl_name in tiers_on_node:
                    p = self.tier_priors[tier_key]
                    est_lat = p["latency_s"] * (1.0 + 0.85 * q_depth + 0.15 * mem_gb)
                    est_eng = p["energy_j"] * (1.0 + 0.25 * q_depth)
                    est_comm = p["comm_kb"] + (prompt_len_bytes / 1024.0)

                    obj = (
                        self._norm(p["loss"], "loss")
                        + lam_l * self._norm(est_comm, "comm_kb")
                        + lam_E * self._norm(est_eng, "energy_j")
                        + lam_tau * self._norm(est_lat, "latency_s")
                    )
                    if obj < best_score:
                        best_score = obj
                        best_action = ("edge", n_idx, mdl_name)

            if best_action is None:
                n0 = alive_nodes[0]
                m0 = sorted(self.verified_node_models[n0])[0]
                best_action = ("edge", n0, m0)

            if self.cloud_healthy:
                cp = self.tier_priors["cloud"]
                cloud_comm = max(6.5, cp["comm_kb"] + 2.0 * (prompt_len_bytes / 1024.0))
                cloud_obj = (
                    self._norm(cp["loss"], "loss")
                    + lam_l * self._norm(cloud_comm, "comm_kb")
                    + lam_E * self._norm(cp["energy_j"], "energy_j")
                    + lam_tau * self._norm(cp["latency_s"], "latency_s")
                )
                if cloud_obj < best_score:
                    best_action = ("cloud", -1, self.cloud.model)
                else:
                    self.active_tasks[best_action[1]] += 1
            else:
                self.active_tasks[best_action[1]] += 1

            return best_action

    def report_node_outcome(self, node_idx: int, model_name: str, tier_key: str,
                            latency_s: float, comm_kb: float, failed: bool, err_msg: str = ""):
        alpha = 0.15
        with self.lock:
            self.active_tasks[node_idx] = max(0, self.active_tasks[node_idx] - 1)
            if failed:
                self.consec_failures[node_idx] = self.consec_failures.get(node_idx, 0) + 1
                print(f"  🚨 [OLLAMA FAILURE] Node {node_idx} ({self.hosts[node_idx]}) model={model_name} failed: {err_msg}")
                if self.consec_failures[node_idx] >= 2:
                    print(f"  ⛔ [SYSTEM ALERT] Node {node_idx} ({self.hosts[node_idx]}) failed {self.consec_failures[node_idx]}x consecutively -> QUARANTINED!")
                    self.quarantined_nodes.add(node_idx)
                    healthy_left = len(self.hosts) - len(self.quarantined_nodes)
                    if healthy_left < 2:
                        print("  🔥 [CRITICAL CLUSTER ALERT] Fewer than 2 healthy Ollama nodes remaining!")
                return

            # 成功则清零连续失败计数并更新先验
            self.consec_failures[node_idx] = 0
            if tier_key in self.tier_priors:
                self.tier_priors[tier_key]["latency_s"] = float(np.clip(
                    alpha * latency_s + (1 - alpha) * self.tier_priors[tier_key]["latency_s"], 1.2, 18.0
                ))
                self.tier_priors[tier_key]["comm_kb"] = (
                    alpha * comm_kb + (1 - alpha) * self.tier_priors[tier_key]["comm_kb"]
                )

    def pick_healthy_fallback_node(self, exclude_idx: int) -> Tuple[int, str]:
        with self.lock:
            cands = [
                i for i in range(len(self.hosts))
                if i != exclude_idx
                and i not in self.quarantined_nodes
                and self.node_alive.get(i, False)
                and self.verified_node_models.get(i)
            ]
            if not cands:
                raise ClusterCrashError("No healthy fallback Ollama worker nodes available!")
            best_i = min(cands, key=lambda i: self.active_tasks[i])
            self.active_tasks[best_i] += 1
            mdl = "qwen2.5:0.5b" if "qwen2.5:0.5b" in self.verified_node_models[best_i] else sorted(self.verified_node_models[best_i])[0]
            return best_i, mdl


class Eq10ExperimentRunner:
    def __init__(self, router: Eq10MultiObjectiveRouter, energy_mon: ClusterEnergyMonitor):
        self.router = router
        self.energy_mon = energy_mon
        self.pmt_net = FastPromptNetwork()
        self.ans_net = FastAnswerNetwork()
        self.gate_lock = threading.Lock()
        self.synth_lock = threading.Lock()
        self._dag_cache = {}

    def _get_dag(self, question: str):
        if question in self._dag_cache:
            return self._dag_cache[question]
        with self.gate_lock:
            try:
                sub_qs = self.pmt_net.extract_subquestions(question, "", "")
                sub_qs = [q for q in sub_qs if len(q.strip()) > 5][:3] or [question]
            except Exception as e:
                print(f"  🚨 [GATE OLLAMA FAILURE on .229]: {e} -> using unsplit question fallback")
                sub_qs = [question]
            embs = self.pmt_net.get_embeddings(sub_qs)
            sim_mat = self.pmt_net.compute_similarity(embs)
            _, edge_sims = self.pmt_net.infer_dependencies(sub_qs, sim_mat, threshold=0.6)

        t_vertices = [f"q{i+1}" for i in range(len(sub_qs))]
        t_edge_sims = [(t_vertices[e[0]], t_vertices[e[1]], float(e[2])) for e in edge_sims]
        t_edges, layers = filter_aov_edges_ultrafast(t_vertices, t_edge_sims, threshold=0.8)
        self._dag_cache[question] = (sub_qs, t_edges, layers)
        return self._dag_cache[question]

    def run_with_lambdas(self, question: str, lam_l: float, lam_E: float, lam_tau: float) -> Dict[str, Any]:
        t0 = time.time()
        self.energy_mon.start()

        sub_qs, t_edges, layers = self._get_dag(question)
        prereqs = {f"q{i+1}": [] for i in range(len(sub_qs))}
        for u, v, _ in t_edges:
            prereqs[v].append(u)

        task_results = {}
        total_comm_bytes = len(question.encode("utf-8"))
        cloud_calls = 0
        tier_counts = {"270m": 0, "0.5b": 0, "heavy": 0, "cloud": 0}
        count_lock = threading.Lock()
        any_fatal_subtask_failure = False

        def _exec(vid: str):
            nonlocal total_comm_bytes, cloud_calls, any_fatal_subtask_failure
            idx = int(vid[1:]) - 1
            sq = sub_qs[idx]
            dep_ctx = "\n".join([f"- {task_results[p][:150]}" for p in prereqs[vid] if p in task_results])
            prompt = sq if not dep_ctx else f"Facts:\n{dep_ctx}\n\nSub-question: {sq}"
            tx_b = len(prompt.encode("utf-8"))

            act_type, node_idx, mdl_name = self.router.select_action_eq10(lam_l, lam_E, lam_tau, tx_b)

            if act_type == "cloud":
                ans, c_lat, _ = self.router.cloud.chat(prompt)
                c_fail = (not ans.strip()) or ("_ERROR:" in ans)
                rx_b = len(ans.encode("utf-8"))
                comm_b = tx_b + rx_b
                if not c_fail:
                    with count_lock:
                        cloud_calls += 1
                        total_comm_bytes += comm_b
                        tier_counts["cloud"] += 1
                    task_results[vid] = ans
                    return
                else:
                    print(f"  🚨 [CLOUD FAILURE]: {ans[:120]} -> disabling cloud and failing over to edge.")
                    self.router.cloud_healthy = False
                    node_idx, mdl_name = self.router.pick_healthy_fallback_node(-1)

            # Edge inference with up to 2 fallback retries on healthy peers
            ans, failed = "", True
            used_mdl = mdl_name
            for attempt in range(3):
                t_node0 = time.time()
                err_msg = ""
                tmp_client = Client(
                    host=self.router.hosts[node_idx],
                    timeout=120.0,
                    headers={"Connection": "close"},
                )
                try:
                    resp = tmp_client.chat(
                        model=used_mdl,
                        messages=[{"role": "user", "content": prompt}],
                        think=False,
                        keep_alive="2m",
                        options={"temperature": 0.2, "num_predict": 90},
                    )
                    ans = resp["message"]["content"]
                    failed = not bool(ans.strip())
                    if failed:
                        err_msg = "Empty response returned by Ollama"
                except Exception as e:
                    ans = ""
                    failed = True
                    err_msg = str(e)

                lat = time.time() - t_node0
                rx_b = len(ans.encode("utf-8"))
                comm_b = tx_b + rx_b
                t_key = "gemma3:270m" if "270m" in used_mdl else ("qwen2.5:0.5b" if "0.5b" in used_mdl else "heavy_edge")

                self.router.report_node_outcome(node_idx, used_mdl, t_key, lat, comm_b / 1024.0, failed, err_msg)

                if not failed:
                    with count_lock:
                        total_comm_bytes += comm_b
                        if "270m" in used_mdl:
                            tier_counts["270m"] += 1
                        elif "0.5b" in used_mdl:
                            tier_counts["0.5b"] += 1
                        else:
                            tier_counts["heavy"] += 1
                    task_results[vid] = ans
                    return

                # 失败时切换到另一台健康节点重试
                if attempt < 2:
                    node_idx, used_mdl = self.router.pick_healthy_fallback_node(node_idx)

            any_fatal_subtask_failure = True
            task_results[vid] = ""

        # 限制单层最大并行度为 3，防止多台 Pi 同时拉起大模型造成电源或内存瞬时尖峰
        for layer in layers:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(2, len(layer))) as ex:
                futs = [ex.submit(_exec, vid) for vid in layer]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()

        subqa_list = [
            {"id": i + 1, "sub_q": sub_qs[i], "sub_a": task_results.get(f"q{i+1}", "")}
            for i in range(len(sub_qs))
            if task_results.get(f"q{i+1}", "").strip()
        ]

        if not subqa_list:
            final_ans = ""
            system_failed = True
        elif len(subqa_list) == 1:
            final_ans = subqa_list[0]["sub_a"]
            system_failed = False
        else:
            with self.synth_lock:
                try:
                    final_ans = self.ans_net.fast_centroid_consolidate(question, subqa_list)
                    system_failed = False
                except Exception as e:
                    print(f"  🚨 [SYNTH OLLAMA FAILURE on .230]: {e} -> using safe text concatenation")
                    final_ans = " ".join(x["sub_a"] for x in subqa_list)
                    system_failed = False

        e_stats = self.energy_mon.stop()
        return {
            "answer": final_ans,
            "latency_s": round(time.time() - t0, 3),
            "comm_kb": round(total_comm_bytes / 1024.0, 3),
            "energy_j": e_stats["total_joules"],
            "cloud_calls": cloud_calls,
            "total_subtasks": len(sub_qs),
            "tier_counts": tier_counts,
            "system_failed": system_failed or any_fatal_subtask_failure,
        }