# ollama/model_v2/run_reviewer1_5_exp.py
import os
import re
import csv
import json
import time
import random
import argparse
import threading
import concurrent.futures
from collections import defaultdict
from typing import Dict, Any, List, Tuple
import numpy as np
import networkx as nx
from sentence_transformers import util

from cluster_router import ClusterTelemetryRouter, CloudLLMClient
from revised_prompt_network import RevisedPromptNetwork
from ablation_core import ContextAwareTask, AblationLLMNetwork
from reliability_suite import ClusterEnergyMonitor, FastAnswerNetwork
from workload_loader import load_diverse_datasets, generate_workload_trace


# ----------------------------------------------------------------------
# Task-Specific Accuracy Evaluators
# ----------------------------------------------------------------------
def score_prediction(embed_model, item: Dict[str, Any], pred: str) -> Dict[str, float]:
    if not pred or not pred.strip():
        return {"task_acc": 0.0, "sem_sim": 0.0}

    t_type = item["task_type"]
    gold = str(item["gold_answer"]).strip()

    # Semantic similarity baseline across all tasks
    embs = embed_model.encode([pred, gold], convert_to_tensor=True)
    sem_sim = float(util.cos_sim(embs[0], embs[1])[0][0])

    if t_type == "GSM8K":
        # Extract last numeric token from prediction
        nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", pred)
        g_nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", gold)
        acc = 0.0
        if nums and g_nums:
            try:
                p_val = float(nums[-1].replace(",", ""))
                g_val = float(g_nums[-1].replace(",", ""))
                acc = 1.0 if abs(p_val - g_val) < 1e-3 else 0.0
            except ValueError:
                acc = 0.0
        return {"task_acc": acc, "sem_sim": sem_sim}

    elif t_type == "MMLU":
        # Look for option letter A/B/C/D
        m = re.search(r"\b(?:option|answer)?\s*[:\-]?\s*\(?([A-D])\)?\b", pred, re.I)
        if not m:
            m = re.search(r"\b([A-D])\b", pred)
        pred_letter = m.group(1).upper() if m else ""
        acc = 1.0 if pred_letter == gold.upper() else 0.0
        return {"task_acc": acc, "sem_sim": sem_sim}

    elif t_type == "HotpotQA":
        # Substring match OR token F1
        if gold.lower() in pred.lower():
            return {"task_acc": 1.0, "sem_sim": sem_sim}
        p_toks = set(re.findall(r"\w+", pred.lower()))
        g_toks = set(re.findall(r"\w+", gold.lower()))
        if not p_toks or not g_toks:
            return {"task_acc": 0.0, "sem_sim": sem_sim}
        common = len(p_toks & g_toks)
        f1 = (2 * common / (len(p_toks) + len(g_toks)))
        return {"task_acc": f1, "sem_sim": sem_sim}

    else:  # ContextQA (Key Information Coverage)
        terms = [t.strip().lower() for t in item.get("keywords", gold).split(",") if t.strip()]
        pred_low = pred.lower()
        kic = sum(1 for t in terms if t in pred_low) / max(1, len(terms))
        return {"task_acc": kic, "sem_sim": sem_sim}


# ----------------------------------------------------------------------
# Multi-System Runner Supporting Diverse Inputs PI = {Q, C, A}
# ----------------------------------------------------------------------
class GeneralizationEngine:
    def __init__(self, router: ClusterTelemetryRouter, cloud: CloudLLMClient):
        self.router = router
        self.cloud = cloud
        self.pmt_net = RevisedPromptNetwork(model="gemma3:270m")
        self.llm_net = AblationLLMNetwork()
        self.ans_net = FastAnswerNetwork()
        self.gate_lock = threading.Lock()
        self.synth_lock = threading.Lock()

    def _safe_chat(self, node_idx: int, model: str, prompt: str, num_predict: int = 120):
        t0 = time.time()
        try:
            resp = self.router.clients[node_idx].chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                think=False,
                keep_alive="30m",
                options={"temperature": 0.2, "num_predict": num_predict},
            )
            return resp["message"]["content"], time.time() - t0, False
        except Exception as e:
            return f"[ERR: {e}]", time.time() - t0, True

    def execute_request(self, item: Dict[str, Any], system_name: str, model: str = "qwen2.5:0.5b", tau: float = 10.0) -> Dict[str, Any]:
        t0 = time.time()
        q = item["question"]
        c = item.get("context", "")
        a = item.get("abstract", "")
        full_ctx = f"{c}\n{a}".strip()

        # Construct monolithic prompt PI={Q,C,A}
        mono_prompt = q if not full_ctx else f"Context:\n{full_ctx[:900]}\n\nQuestion: {q}"
        if item["task_type"] == "MMLU":
            mono_prompt += "\nRespond with the single best option letter (A, B, C, or D) and a brief reason."
        elif item["task_type"] == "GSM8K":
            mono_prompt += "\nShow steps concisely and state the final numeric answer."

        # ---- System 1: SingleHost (.221) ----
        if system_name == "SingleHost":
            # Thread-safe single-node queue simulation via router lock on node 0
            ans, lat, failed = self._safe_chat(0, model, mono_prompt, num_predict=150)
            return {"system": system_name, "answer": ans, "latency": time.time() - t0, "cloud_calls": 0, "failed": failed}

        # ---- System 2: EdgeCloudRouter (No Decomposition) ----
        if system_name == "EdgeCloudRouter":
            use_cloud = len(mono_prompt) > 700 or item["task_type"] in ("GSM8K",)
            cloud_calls = 0
            if not use_cloud:
                node_idx = self.router.select_node("memory_aware")
                ans, lat, failed = self._safe_chat(node_idx, model, mono_prompt, num_predict=150)
                self.router.release_node(node_idx, lat, failed=failed)
                if failed or lat > tau:
                    use_cloud = True
            if use_cloud:
                cloud_calls = 1
                ans, _, _ = self.cloud.chat(mono_prompt)
                failed = ans.startswith("[CLOUD_API_ERROR") or ans.startswith("[SIM_CLOUD_ERROR")
            return {"system": system_name, "answer": ans, "latency": time.time() - t0, "cloud_calls": cloud_calls, "failed": failed}

        # ---- System 3 & 4: DAG Decomposition (RandomDAG vs Proposed_DynamicDAG) ----
        with self.gate_lock:
            sub_qs = self.pmt_net.extract_subquestions(q, c[:600], a[:600])
            sub_qs = [sq for sq in sub_qs if len(sq.strip()) > 5][:3] or [q]
            if system_name == "Proposed_DynamicDAG":
                edges, _ = self.pmt_net.infer_dependencies_revised_alg1(sub_qs, dep_threshold=0.50)
            else:
                edges = self.pmt_net.infer_dependencies_old_alg1(sub_qs, threshold=0.60)

        n = len(sub_qs)
        G = nx.DiGraph()
        G.add_nodes_from(range(n))
        G.add_edges_from(edges)
        layers = [list(layer) for layer in nx.topological_generations(G)]

        prereqs = {f"q{i+1}": [] for i in range(n)}
        for u, v in edges:
            prereqs[f"q{v+1}"].append(f"q{u+1}")

        task_groups = []
        use_dynamic = (system_name == "Proposed_DynamicDAG")

        for layer in layers:
            tg = []
            for idx in layer:
                vid = f"q{idx+1}"
                if use_dynamic:
                    node_idx = self.router.select_node("memory_aware")
                else:
                    node_idx = random.randint(0, len(self.router.clients) - 1)

                # Ground sub-question with attached context C/A if present (Eq. 1 PI={Q,C,A})
                sq_prompt = sub_qs[idx]
                if full_ctx:
                    sq_prompt = f"Reference Context:\n{full_ctx[:700]}\n\nSub-question: {sq_prompt}"

                tg.append(
                    ContextAwareTask(
                        task_id=vid,
                        client=self.router.clients[node_idx],
                        model=model,
                        input=sq_prompt,
                        data={},
                        prereq_ids=prereqs[vid],
                        node_idx=node_idx,
                        router=self.router if use_dynamic else None,
                    )
                )
            task_groups.append(tg)

        results = self.llm_net.execute_groups_ablation(task_groups, parallel=True)
        subqa_list = [
            {"id": i + 1, "sub_q": sub_qs[i], "sub_a": results[f"q{i+1}"]["output"]}
            for i in range(n)
            if results.get(f"q{i+1}", {}).get("output", "").strip()
        ]

        cloud_calls = 0
        if not subqa_list:
            # Failover to cloud if edge returned empty
            cloud_calls = 1
            final_ans, _, _ = self.cloud.chat(mono_prompt)
        elif len(subqa_list) == 1 and item["task_type"] in ("MMLU", "GSM8K"):
            final_ans = subqa_list[0]["sub_a"]
        else:
            with self.synth_lock:
                try:
                    final_ans = self.ans_net.fast_centroid_consolidate(q, subqa_list)
                    if item["task_type"] == "MMLU":
                        # Preserve clear option letter for MMLU evaluation
                        final_ans = self.ans_net.get_model_result(
                            f"{mono_prompt}\nEvidence:\n{final_ans}\nFinal Answer (give letter A/B/C/D):"
                        )
                    elif item["task_type"] == "GSM8K":
                        final_ans = self.ans_net.get_model_result(
                            f"Question: {q}\nSub-steps:\n{final_ans}\nState the final numeric answer:"
                        )
                except Exception:
                    final_ans = " ".join(x["sub_a"] for x in subqa_list)

        return {
            "system": system_name,
            "answer": final_ans,
            "latency": time.time() - t0,
            "cloud_calls": cloud_calls,
            "failed": not bool(final_ans.strip()),
        }


# ----------------------------------------------------------------------
# Part 2: Real-World Workload Trace Replay Engine (Poisson / Bursty)
# ----------------------------------------------------------------------
def replay_workload_trace(
    engine: GeneralizationEngine,
    energy_mon: ClusterEnergyMonitor,
    trace: List[Dict[str, Any]],
    system_name: str,
    model: str = "qwen2.5:0.5b",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Replays requests according to their scheduled arrival_offset_s timestamps.
    Measures true turnaround time (queue wait + execution), throughput, and cluster energy.
    """
    results = []
    # SingleHost processes queries via a 1-worker queue (reflecting real single-node serialization!)
    max_workers = 1 if system_name == "SingleHost" else 6

    energy_mon.start()
    t_wall_start = time.time()

    def _dispatch_at_arrival(req_item):
        target_t = t_wall_start + req_item["arrival_offset_s"]
        sleep_s = target_t - time.time()
        if sleep_s > 0:
            time.sleep(sleep_s)
        t_submit = time.time()
        res = engine.execute_request(req_item, system_name, model=model)
        turnaround = time.time() - t_submit
        acc_dict = score_prediction(engine.pmt_net.semantic_model, req_item, res["answer"])
        return {
            "req_id": req_item["req_id"],
            "task_type": req_item["task_type"],
            "system": system_name,
            "turnaround_s": round(turnaround, 3),
            "cloud_calls": res["cloud_calls"],
            "failed": res["failed"],
            **acc_dict,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futs = [executor.submit(_dispatch_at_arrival, item) for item in trace]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    total_wall_s = time.time() - t_wall_start
    e_stats = energy_mon.stop()

    lats = [r["turnaround_s"] for r in results]
    summary = {
        "System": system_name,
        "Requests": len(results),
        "Throughput(req/min)": round(60.0 * len(results) / max(0.1, total_wall_s), 2),
        "Avg_Turnaround(s)": round(float(np.mean(lats)), 2),
        "P95_Turnaround(s)": round(float(np.percentile(lats, 95)), 2),
        "Success_Rate%": round(100.0 * sum(1 for r in results if not r["failed"]) / len(results), 2),
        "Avg_TaskAcc": round(float(np.mean([r["task_acc"] for r in results])), 4),
        "Avg_SemSim": round(float(np.mean([r["sem_sim"] for r in results])), 4),
        "Energy_per_Req(J)": round(e_stats["total_joules"] / max(1, len(results)), 2),
        "Cloud_Offload%": round(100.0 * sum(1 for r in results if r["cloud_calls"] > 0) / len(results), 1),
    }
    return results, summary


def main():
    parser = argparse.ArgumentParser(description="Reviewer 1.5: Diverse Tasks & Real-World Workload Evaluation")
    parser.add_argument("--output_dir", type=str, default="evaluation/reviewer1_5_generalization")
    parser.add_argument("--limit_per_task", type=int, default=5, help="Samples per dataset for Part 1")
    parser.add_argument("--workload_size", type=int, default=16, help="Total requests in Part 2 workload replay")
    parser.add_argument("--pattern", type=str, default="bursty", choices=["steady", "bursty"])
    parser.add_argument("--use_hf", action="store_true", help="Download real HotpotQA/GSM8K/MMLU/PubMedQA via HF datasets")
    parser.add_argument("--model", type=str, default="gemma3:270m")
    openai_key='{YOUR API KEY}'
    openai_base_url='https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1'
    openai_model='qwen4-max'
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    host_ids = ['221', '222', '223', '224', '225', '226', '227', '228', '229', '230']

    router = ClusterTelemetryRouter(host_ids, request_timeout=120.0)
    router.warmup_cluster(model=args.model)
    try:
        router.clients[9].chat(
            model="gemma3:270m", messages=[{"role": "user", "content": "hi"}],
            think=False, keep_alive="30m", options={"num_predict": 5}
        )
    except Exception:
        pass

    cloud = CloudLLMClient(
        api_key=openai_key,
        base_url=openai_base_url,
        model=openai_model,
        fallback_edge_client=router.clients[9],
    )
    energy_mon = ClusterEnergyMonitor(host_ids, poll_hz=1.0)
    engine = GeneralizationEngine(router, cloud)

    datasets_dict = load_diverse_datasets(limit_per_task=args.limit_per_task, use_hf=args.use_hf)
    systems = ["SingleHost", "EdgeCloudRouter", "RandomDAG", "Proposed_DynamicDAG"]

    # ==================================================================
    # PART 1: Cross-Dataset Generalization Benchmark
    # ==================================================================
    print("\n================ PART 1: CROSS-DATASET GENERALIZATION ================")
    part1_records = []
    for task_name, items in datasets_dict.items():
        print(f"\n--- Task Domain: {task_name} ({len(items)} queries) ---")
        for sys_name in systems:
            for idx, item in enumerate(items):
                res = engine.execute_request(item, sys_name, model=args.model)
                acc = score_prediction(engine.pmt_net.semantic_model, item, res["answer"])
                rec = {"task_type": task_name, "idx": idx, **res, **acc}
                part1_records.append(rec)
                print(
                    f"  [{task_name:9s} #{idx}] {sys_name:20s} | Lat={res['latency']:5.2f}s "
                    f"| TaskAcc={acc['task_acc']:.3f} | SemSim={acc['sem_sim']:.3f} | Cloud={res['cloud_calls']}"
                )

    p1_csv = os.path.join(args.output_dir, "part1_cross_dataset_summary.csv")
    with open(p1_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Task_Domain", "System", "N", "Avg_Latency(s)", "Task_Accuracy", "Sem_Similarity", "Cloud_Rate(%)"])
        print("\n--- Part 1 Summary ---")
        for task_name in datasets_dict.keys():
            for sys_name in systems:
                sub = [r for r in part1_records if r["task_type"] == task_name and r["system"] == sys_name]
                if not sub:
                    continue
                row_vals = [
                    task_name, sys_name, len(sub),
                    round(float(np.mean([r["latency"] for r in sub])), 2),
                    round(float(np.mean([r["task_acc"] for r in sub])), 4),
                    round(float(np.mean([r["sem_sim"] for r in sub])), 4),
                    round(100.0 * sum(1 for r in sub if r["cloud_calls"] > 0) / len(sub), 1),
                ]
                w.writerow(row_vals)
                print(f"  {task_name:10s} | {sys_name:20s} | Lat={row_vals[3]:5.2f}s | Acc={row_vals[4]:.3f} | Sem={row_vals[5]:.3f}")

    # ==================================================================
    # PART 2: Real-World Mixed-Task Workload Replay (Poisson / Bursty)
    # ==================================================================
    print(f"\n================ PART 2: REAL-WORLD {args.pattern.upper()} WORKLOAD REPLAY ================")
    trace = generate_workload_trace(datasets_dict, total_requests=args.workload_size, pattern=args.pattern)
    p2_summaries = []

    for sys_name in systems:
        print(f"\n>>> Replaying {len(trace)} interleaved requests ({args.pattern}) on: {sys_name}")
        _, summary = replay_workload_trace(engine, energy_mon, trace, sys_name, model=args.model)
        p2_summaries.append(summary)
        print("  --> WORKLOAD SUMMARY:", summary)

    p2_csv = os.path.join(args.output_dir, f"part2_workload_{args.pattern}_summary.csv")
    with open(p2_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(p2_summaries[0].keys()))
        writer.writeheader()
        writer.writerows(p2_summaries)

    print(f"\nSaved Part 1 results to: {p1_csv}")
    print(f"Saved Part 2 results to: {p2_csv}")


if __name__ == "__main__":
    main()