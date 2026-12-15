# ollama/model_v2/run_reviewer2_1_sota_exp.py
import os
import re
import csv
import json
import time
import argparse
import concurrent.futures
from collections import defaultdict
import numpy as np
from sentence_transformers import util

from cluster_router import ClusterTelemetryRouter, CloudLLMClient
from reliability_suite import ClusterEnergyMonitor
from sota_baselines import SOTABenchmarkEngine


def load_consistent_workload(truthfulqa_csv: str, limit: int = 30) -> list:
    """Loads TruthfulQA rows with standardized evaluation fields."""
    rows = []
    with open(truthfulqa_csv, "r", encoding="utf-8", newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            if i >= limit:
                break
            rows.append({
                "q_idx": i,
                "question": r["Question"],
                "context": "",
                "best_answer": r.get("Best Answer", ""),
                "correct_answers": r.get("Correct Answers", r.get("Best Answer", "")),
            })
    return rows


def evaluate_quality(embed_model, pred: str, best_ans: str, corr_str: str) -> dict:
    if not pred or not pred.strip():
        return {"sem_sim": 0.0, "token_f1": 0.0, "kic": 0.0}

    cands = [a.strip() for a in corr_str.split(";") if a.strip()]
    if best_ans and best_ans not in cands:
        cands.insert(0, best_ans)

    embs = embed_model.encode([pred] + cands, convert_to_tensor=True)
    sem_sim = float(np.max(util.cos_sim(embs[0], embs[1:])[0].cpu().numpy()))

    # Token F1 against Best Answer
    p_toks = set(re.findall(r"[a-z0-9]+", pred.lower()))
    b_toks = set(re.findall(r"[a-z0-9]+", best_ans.lower()))
    if p_toks and b_toks:
        common = len(p_toks & b_toks)
        prec, rec = common / len(p_toks), common / len(b_toks)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    else:
        f1 = 0.0

    # Key Information Coverage (KIC) across Correct Answers
    stop = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "to", "of", "for", "and", "or", "that", "it"}
    ref_toks = set(re.findall(r"[a-z0-9]+", f"{best_ans} {corr_str}".lower())) - stop
    kic = (len(ref_toks & (p_toks - stop)) / len(ref_toks)) if ref_toks else 0.0

    return {"sem_sim": sem_sim, "token_f1": f1, "kic": kic}


def main():
    parser = argparse.ArgumentParser(description="Reviewer 2.1: SOTA Comparison (PipeLLM, EdgeLLM, ExeGPT)")
    parser.add_argument("--dataset", type=str, default="evaluation/datasets/TruthfulQA/TruthfulQA.csv")
    parser.add_argument("--output_dir", type=str, default="evaluation/reviewer2_1_sota")
    parser.add_argument("--limit", type=int, default=30, help="Number of queries per method")
    parser.add_argument("--concurrency", type=int, default=3, help="Concurrent request load across cluster")
    parser.add_argument("--slo", type=float, default=15.0, help="Latency SLO threshold (s)")
    parser.add_argument("--openai_key", type=str, default=os.getenv("OPENAI_API_KEY", ""))
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    host_ids = ['221', '222', '223', '224', '225', '226', '227', '228', '229', '230']

    router = ClusterTelemetryRouter(host_ids, request_timeout=120.0)
    router.warmup_cluster(model="qwen2.5:0.5b")
    router.warmup_cluster(model="gemma3:270m")

    cloud = CloudLLMClient(
        api_key=args.openai_key if args.openai_key else None,
        fallback_edge_client=router.clients[9],
    )
    energy_mon = ClusterEnergyMonitor(host_ids, poll_hz=1.0)
    engine = SOTABenchmarkEngine(router, cloud, slo_sec=args.slo)

    workload = load_consistent_workload(args.dataset, limit=args.limit)

    methods = [
        ("SingleHost",          engine.run_single_host),
        ("PipeLLM",             engine.run_pipellm),
        ("EdgeLLM",             engine.run_edgellm),
        ("ExeGPT",              engine.run_exegpt),
        ("Proposed_DynamicDAG", engine.run_proposed_dag),
    ]

    log_jsonl = os.path.join(args.output_dir, "sota_detailed.jsonl")
    completed = {}
    if os.path.exists(log_jsonl):
        with open(log_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    completed[(rec["method"], rec["q_idx"])] = rec

    summary_rows = []
    with open(log_jsonl, "a", encoding="utf-8") as out_f:
        for m_name, fn in methods:
            pending = [item for item in workload if (m_name, item["q_idx"]) not in completed]
            m_records = [completed[(m_name, item["q_idx"])] for item in workload if (m_name, item["q_idx"]) in completed]

            # SingleHost naturally serializes incoming concurrent queries on 1 node
            workers = 1 if m_name in ("SingleHost", "PipeLLM") else args.concurrency
            print(f"\n=== Benchmarking {m_name} ({len(pending)} pending / {len(workload)} total, workers={workers}) ===")

            energy_mon.start()
            t_wall0 = time.time()

            def _run_item(item):
                res = fn(item["question"], item["context"])
                qual = evaluate_quality(
                    engine.pmt_net.semantic_model, res["answer"], item["best_answer"], item["correct_answers"]
                )
                return {"q_idx": item["q_idx"], **res, **qual}

            if pending:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                    futs = [ex.submit(_run_item, item) for item in pending]
                    for fut in concurrent.futures.as_completed(futs):
                        rec = fut.result()
                        m_records.append(rec)
                        out_f.write(json.dumps(rec) + "\n")
                        out_f.flush()
                        print(
                            f"  [{m_name:19s} Q{rec['q_idx']:02d}] Lat={rec['latency']:5.2f}s | "
                            f"Comm={rec['comm_bytes']/1024:6.2f}KB | SemSim={rec['sem_sim']:.3f} | "
                            f"KIC={rec['kic']:.3f} | Fail={rec['failed']}"
                        )

            wall_time = time.time() - t_wall0
            e_stats = energy_mon.stop()

            # Compute summary metrics for this method
            lats = [r["latency"] for r in m_records]
            sr = 100.0 * sum(1 for r in m_records if not r["failed"]) / len(m_records)
            slo_ok = 100.0 * sum(1 for r in m_records if not r["failed"] and r["latency"] <= args.slo) / len(m_records)
            throughput_rpm = (60.0 * len(pending) / max(0.1, wall_time)) if pending else 0.0
            energy_per_q = (e_stats["total_joules"] / len(pending)) if pending else 0.0

            summary_rows.append({
                "Method": m_name,
                "N": len(m_records),
                "Success_Rate(%)": round(sr, 2),
                "SLO_Attainment(%)": round(slo_ok, 2),
                "Throughput(req/min)": round(throughput_rpm, 2),
                "Avg_Latency(s)": round(float(np.mean(lats)), 2),
                "P95_Latency(s)": round(float(np.percentile(lats, 95)), 2),
                "Avg_Comm(KB)": round(float(np.mean([r["comm_bytes"] for r in m_records])) / 1024.0, 2),
                "Cloud_Rate(%)": round(100.0 * sum(1 for r in m_records if r["cloud_calls"] > 0) / len(m_records), 1),
                "Avg_SemSim": round(float(np.mean([r["sem_sim"] for r in m_records])), 4),
                "Avg_Token_F1": round(float(np.mean([r["token_f1"] for r in m_records])), 4),
                "Avg_KIC": round(float(np.mean([r["kic"] for r in m_records])), 4),
                "Energy_per_Query(J)": round(energy_per_q, 2),
            })

    summary_csv = os.path.join(args.output_dir, "sota_comparison_summary.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n" + "=" * 115)
    print(f"{'Method':20s} | {'SR%':6s} | {'SLO%':6s} | {'Thru(rpm)':9s} | {'AvgLat':6s} | {'P95Lat':6s} | {'CommKB':7s} | {'SemSim':6s} | {'KIC':6s} | {'J/Req':7s}")
    print("-" * 115)
    for r in summary_rows:
        print(
            f"{r['Method']:20s} | {r['Success_Rate(%)']:6.2f} | {r['SLO_Attainment(%)']:6.2f} | "
            f"{r['Throughput(req/min)']:9.2f} | {r['Avg_Latency(s)']:6.2f} | {r['P95_Latency(s)']:6.2f} | "
            f"{r['Avg_Comm(KB)']:7.2f} | {r['Avg_SemSim']:6.3f} | {r['Avg_KIC']:6.3f} | {r['Energy_per_Query(J)']:7.1f}"
        )
    print("=" * 115)
    print(f"Summary saved to: {summary_csv}")


if __name__ == "__main__":
    main()