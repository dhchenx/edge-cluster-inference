# ollama/model_v2/cluster_router.py
import time
import json
import urllib.request
import threading
from typing import Dict, List, Optional, Tuple
from ollama import Client

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


class ClusterTelemetryRouter:
    def __init__(self, host_ids: List[str], port: int = 11434, request_timeout: float = 120.0):
        self.hosts = [f"http://192.168.1.{hid}:{port}" for hid in host_ids]
        # 调大 timeout 至 120s，防止树莓派 CPU 推理排队时读超时
        self.clients = [Client(host=h, timeout=request_timeout) for h in self.hosts]
        self.lock = threading.Lock()

        self.active_tasks = {i: 0 for i in range(len(self.hosts))}
        self.ewma_latency = {i: 3.0 for i in range(len(self.hosts))}
        self.node_alive = {i: True for i in range(len(self.hosts))}
        self.node_loaded_mem_mb = {i: 0.0 for i in range(len(self.hosts))}

    def warmup_cluster(self, model: str = "qwen2.5:0.5b"):
        """实验前预热所有存活的树莓派节点，使模型常驻内存（消除冷加载时间）"""
        print(f"Warming up {model} across cluster nodes...")
        def _warm(idx):
            try:
                self.clients[idx].chat(
                    model=model,
                    messages=[{"role": "user", "content": "hi"}],
                    think=False,
                    keep_alive="30m",
                    options={"num_predict": 5}
                )
            except Exception as e:
                print(f"  [Warmup skip] node {idx} ({self.hosts[idx]}): {e}")

        threads = [threading.Thread(target=_warm, args=(i,)) for i in range(len(self.clients))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        print("Cluster warmup completed.")

    def probe_node_memory(self, node_idx: int) -> Tuple[bool, float]:
        url = f"{self.hosts[node_idx]}/api/ps"
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = data.get("models", [])
                mem_bytes = sum(m.get("size", 0) for m in models)
                return True, mem_bytes / (1024 * 1024)
        except Exception:
            return False, 99999.0

    def refresh_cluster_status(self):
        def _probe(idx):
            alive, mem_mb = self.probe_node_memory(idx)
            with self.lock:
                self.node_alive[idx] = alive
                self.node_loaded_mem_mb[idx] = mem_mb

        threads = [threading.Thread(target=_probe, args=(i,)) for i in range(len(self.hosts))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def select_node(self, strategy: str = "memory_aware", candidate_indices: Optional[List[int]] = None) -> int:
        if candidate_indices is None:
            candidate_indices = list(range(len(self.hosts)))

        self.refresh_cluster_status()

        with self.lock:
            alive_nodes = [i for i in candidate_indices if self.node_alive[i]]
            if not alive_nodes:
                alive_nodes = candidate_indices

            def score_fn(idx: int) -> float:
                q_penalty = self.active_tasks[idx] * 10.0
                lat_penalty = self.ewma_latency[idx]
                mem_penalty = self.node_loaded_mem_mb[idx] / 1024.0

                if strategy == "memory_aware":
                    return q_penalty + 0.6 * mem_penalty + 0.4 * lat_penalty
                elif strategy == "latency_aware":
                    return q_penalty + lat_penalty
                else:
                    return float(self.active_tasks[idx])

            best_idx = min(alive_nodes, key=score_fn)
            self.active_tasks[best_idx] += 1
            return best_idx

    def release_node(self, node_idx: int, observed_latency: float, failed: bool = False):
        with self.lock:
            self.active_tasks[node_idx] = max(0, self.active_tasks[node_idx] - 1)
            if failed:
                self.ewma_latency[node_idx] = min(60.0, self.ewma_latency[node_idx] * 2.0)
            else:
                alpha = 0.3
                self.ewma_latency[node_idx] = alpha * observed_latency + (1 - alpha) * self.ewma_latency[node_idx]


class CloudLLMClient:
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None,
                 model: str = "gpt-4o-mini", fallback_edge_client: Optional[Client] = None,
                 fallback_local_model: str = "qwen2.5:0.5b"):
        self.model = model
        self.use_real_api = bool(api_key and OpenAI is not None)
        self.fallback_client = fallback_edge_client
        # 默认用轻量且已预热的 0.5b（或确保 1.5b 已拉取），避免在 .230 上频繁换模型卡死
        self.fallback_local_model = fallback_local_model
        self._sem = threading.Semaphore(2)  # 限制对模拟云节点的并发冲击
        if self.use_real_api:
            self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=60.0)
        else:
            self.client = None

    def chat(self, prompt: str, temperature: float = 0.2) -> Tuple[str, float, int]:
        t0 = time.time()
        if self.use_real_api:
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=256,
                )
                text = resp.choices[0].message.content or ""
                tokens = resp.usage.total_tokens if resp.usage else len(text.split())
                return text, time.time() - t0, tokens
            except Exception as e:
                return f"[CLOUD_API_ERROR: {e}]", time.time() - t0, 0
        else:
            time.sleep(0.35)
            if self.fallback_client is not None:
                with self._sem:
                    try:
                        resp = self.fallback_client.chat(
                            model=self.fallback_local_model,
                            messages=[{"role": "user", "content": prompt}],
                            think=False,
                            keep_alive="30m",
                            options={"temperature": temperature, "num_predict": 180},
                        )
                        text = resp["message"]["content"]
                        return text, time.time() - t0, len((prompt + text).split())
                    except Exception as e:
                        return f"[SIM_CLOUD_ERROR: {e}]", time.time() - t0, 0
            text = f"[Simulated Cloud Response to: {prompt[:50]}]"
            return text, time.time() - t0, len((prompt + text).split())