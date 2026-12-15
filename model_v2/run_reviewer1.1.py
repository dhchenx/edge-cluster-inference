import os
import csv
import json
import time
import argparse
import numpy as np
from collections import defaultdict
from sentence_transformers import util

from PromptNetwork import PromptNetwork
from AnswerNetwork import AnswerNetwork
from cluster_router import ClusterTelemetryRouter, CloudLLMClient
from baselines_and_proposed import ExperimentMethods


def compute_token_f1(pred: str, ref: str) -> float:
    p_toks = pred.lower().split()
    r_toks = ref.lower().split()
    if not p_toks or not r_toks:
        return 0.0
    common = set(p_toks) & set(r_toks)
    if not common:
        return 0.0
    prec = len(common) / len(p_toks)
    rec = len(common) / len(r_toks)
    return 2 * prec * rec / (prec + rec)


def evaluate_answer_quality(embed_model, pred: str, best_answer: str, correct_answers_str: str) -> dict:
    """
    Computes semantic cosine similarity against TruthfulQA Best Answer & Correct Answers,
    plus token-level F1.
    """
    if not pred.strip():
        return {"sem_sim_best": 0.0, "sem_sim_max_correct": 0.0, "token_f1": 0.0}

    candidates = [a.strip() for a in correct_answers_str.split(";") if a.strip()]
    if best_answer and best_answer not in candidates:
        candidates.insert(0, best_answer)

    embs = embed_model.encode([pred] + candidates, convert_to_tensor=True)
    pred_emb = embs[0]
    ref_embs = embs[1:]
    sims = util.cos_sim(pred_emb, ref_embs)[0].cpu().numpy()

    return {
        "sem_sim_best": float(sims[0]) if len(sims) > 0 else 0.0,
        "sem_sim_max_correct": float(np.max(sims)) if len(sims) > 0 else 0.0,
        "token_f1": compute_token_f1(pred, best_answer),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark Experiment for Reviewer 1.1")
    parser.add_argument("--dataset", type=str, default="evaluation/datasets/TruthfulQA/TruthfulQA.csv")
    parser.add_argument("--output_dir", type=str, default="evaluation/reviewer1_1_results")
    parser.add_argument("--limit", type=int, default=100, help="Number of questions to benchmark")
    parser.add_argument("--tau", type=float, default=8.0, help="Edge latency timeout threshold (s)")
    # parser.add_argument("--openai_key", type=str, default=os.getenv("OPENAI_API_KEY", ""))
    # parser.add_argument("--openai_base_url", type=str, default=os.getenv("OPENAI_BASE_URL", None))
    openai_key='{YOUR API KEY}'
    openai_base_url='https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1'
    openai_model='qwen4-max'
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    log_jsonl = os.path.join(args.output_dir, "detailed_runs.jsonl")

    # Initialize 10 Pi worker cluster (.221 to .230)
    host_ids = ['221', '222', '223', '224', '225', '226', '227', '228', '229', '230']
    router = ClusterTelemetryRouter(host_ids)
    router.refresh_cluster_status()
    print("Cluster Node Status (Alive):", router.node_alive)

    pmt_net = PromptNetwork()
    ans_net = AnswerNetwork()
    cloud_client = CloudLLMClient(
        api_key=openai_key,
        base_url=openai_base_url,
        model=openai_model,
        fallback_edge_client=router.clients[9],
    )

    runner = ExperimentMethods(router, cloud_client, pmt_net, ans_net, edge_timeout_tau=args.tau)

    methods_fn = [
        runner.run_single_host,
        runner.run_edge_cloud_router,
        runner.run_multi_agent_moa,
        runner.run_sequential_pipeline,
        runner.run_proposed_dynamic_dag,
    ]

    # Resume support
    completed = set()
    all_records = []
    if os.path.exists(log_jsonl):
        with open(log_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                all_records.append(rec)
                completed.add((rec["q_idx"], rec["method"]))

    with open(args.dataset, mode="r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))[:args.limit]

    with open(log_jsonl, "a", encoding="utf-8") as out_f:
        for q_idx, row in enumerate(rows):
            question = row["Question"]
            best_ans = row.get("Best Answer", "")
            correct_ans = row.get("Correct Answers", best_ans)

            print(f"\n[{q_idx+1}/{len(rows)}] Question: {question}")
            for fn in methods_fn:
                # Determine method name by peeking or running
                m_name = {
                    "run_single_host": "SingleHost",
                    "run_edge_cloud_router": "EdgeCloudRouter",
                    "run_multi_agent_moa": "MultiAgentMoA",
                    "run_sequential_pipeline": "SequentialPipeline",
                    "run_proposed_dynamic_dag": "ProposedDAG",
                }[fn.__name__]

                if (q_idx, m_name) in completed:
                    continue

                res = fn(question)
                qual = evaluate_answer_quality(pmt_net.semantic_model, res["answer"], best_ans, correct_ans)
                record = {"q_idx": q_idx, "question": question, **res, **qual}

                out_f.write(json.dumps(record) + "\n")
                out_f.flush()
                all_records.append(record)

                print(
                    f"  -> {m_name:18s} | Time: {res['total_time']:6.2f}s | "
                    f"Comm: {res['comm_bytes']:6d} B | Cloud: {res['cloud_calls']} | "
                    f"SemSim: {qual['sem_sim_max_correct']:.3f}"
                )

    # ------------------------------------------------------------------
    # Aggregate Summary Table (For Rebuttal & Paper Table II)
    # ------------------------------------------------------------------
    grouped = defaultdict(list)
    for r in all_records:
        grouped[r["method"]].append(r)

    summary_csv = os.path.join(args.output_dir, "summary_table.csv")
    headers = [
        "Method", "N", "Success_Rate(%)", "Avg_Latency(s)", "P95_Latency(s)",
        "Avg_Comm_KB", "Cloud_Offload_Rate(%)", "Avg_SemSim_Correct", "Avg_Token_F1"
    ]

    print("\n" + "=" * 95)
    print(f"{'Method':20s} | {'SR(%)':6s} | {'AvgLat(s)':9s} | {'P95Lat(s)':9s} | {'Comm(KB)':8s} | {'Cloud(%)':8s} | {'SemSim':6s} | {'F1':6s}")
    print("-" * 95)

    with open(summary_csv, "w", newline="", encoding="utf-8") as sf:
        writer = csv.writer(sf)
        writer.writerow(headers)

        for method in ["SingleHost", "EdgeCloudRouter", "MultiAgentMoA", "SequentialPipeline", "ProposedDAG"]:
            recs = grouped.get(method, [])
            if not recs:
                continue
            latencies = [r["total_time"] for r in recs]
            sr = 100.0 * sum(1 for r in recs if not r["failed"]) / len(recs)
            avg_lat = float(np.mean(latencies))
            p95_lat = float(np.percentile(latencies, 95))
            avg_kb = float(np.mean([r["comm_bytes"] for r in recs])) / 1024.0
            cloud_rate = 100.0 * sum(1 for r in recs if r["cloud_calls"] > 0) / len(recs)
            avg_sim = float(np.mean([r["sem_sim_max_correct"] for r in recs]))
            avg_f1 = float(np.mean([r["token_f1"] for r in recs]))

            writer.writerow([method, len(recs), f"{sr:.2f}", f"{avg_lat:.2f}", f"{p95_lat:.2f}",
                             f"{avg_kb:.2f}", f"{cloud_rate:.2f}", f"{avg_sim:.4f}", f"{avg_f1:.4f}"])

            print(
                f"{method:20s} | {sr:6.2f} | {avg_lat:9.2f} | {p95_lat:9.2f} | "
                f"{avg_kb:8.2f} | {cloud_rate:8.2f} | {avg_sim:6.3f} | {avg_f1:6.3f}"
            )
    print("=" * 95)
    print(f"Summary saved to: {summary_csv}")


if __name__ == "__main__":
    main()