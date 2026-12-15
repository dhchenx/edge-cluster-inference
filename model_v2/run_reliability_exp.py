# ollama/model_v2/run_reliability_exp.py
import os
import csv
import json
import argparse
import numpy as np
from sentence_transformers import util

from cluster_router import CloudLLMClient
from reliability_suite import ClusterEnergyMonitor, FaultInjectionRouter, ReliabilityRunner


def sem_accuracy(embed_model, pred: str, best_ans: str, corr_str: str) -> float:
    if not pred or not pred.strip():
        return 0.0
    cands = [a.strip() for a in corr_str.split(";") if a.strip()]
    if best_ans and best_ans not in cands:
        cands.insert(0, best_ans)
    if not cands:
        return 0.0
    embs = embed_model.encode([pred] + cands, convert_to_tensor=True)
    return float(np.max(util.cos_sim(embs[0], embs[1:])[0].cpu().numpy()))


def summarize_group(records: list, label: str) -> dict:
    n = len(records)
    if n == 0:
        return {}
    rel_pct = 100.0 * sum(1 for r in records if r["within_deadline"]) / n
    sr_pct = 100.0 * sum(1 for r in records if not r["failed"]) / n
    lats = [r["total_time"] for r in records]
    failover_lats = [r["failover_time"] for r in records if r["retries"] > 0 or r["cloud_calls"] > 0]
    mttr = float(np.mean(failover_lats)) if failover_lats else 0.0
    return {
        "Scenario": label,
        "N": n,
        "Reliability_R(t)%": round(rel_pct, 2),
        "Success_Rate%": round(sr_pct, 2),
        "Avg_Lat(s)": round(float(np.mean(lats)), 2),
        "P95_Lat(s)": round(float(np.percentile(lats, 95)), 2),
        "MTTR(s)": round(mttr, 2),
        "Avg_Energy(J)": round(float(np.mean([r["total_joules"] for r in records])), 2),
        "Avg_EDP": round(float(np.mean([r["edp"] for r in records])), 1),
        "ODRR%": round(float(np.mean([r["odrr"] for r in records])), 1),
        "Avg_SemSim": round(float(np.mean([r["sem_sim"] for r in records])), 4),
        "Pruned_Outliers": sum(r["pruned"] for r in records),
    }


def main():
    parser = argparse.ArgumentParser(description="Reliability & Fault-Tolerance Experiments (Reviewer 1.3 & 2.5)")
    parser.add_argument("--dataset", type=str, default="evaluation/datasets/TruthfulQA/TruthfulQA.csv")
    parser.add_argument("--output_dir", type=str, default="evaluation/reliability_results")
    parser.add_argument("--limit", type=int, default=30, help="Questions per scenario")
    parser.add_argument("--tau", type=float, default=7.5, help="Edge latency timeout tau (s)")
    parser.add_argument("--deadline", type=float, default=45.0, help="SLA deadline in seconds")
    parser.add_argument("--scenarios", type=str, default="ALL",
                        help="Comma-separated scenario prefixes (e.g., A0,A1,A3,C1,D) or ALL")
    openai_key=''
    openai_base_url='https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1'
    openai_model='qwen4-max'
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    host_ids = ['221', '222', '223', '224', '225', '226', '227', '228', '229', '230']

    router = FaultInjectionRouter(host_ids)
    router.warmup_cluster(model="qwen2.5:0.5b")
    try:
        router.clients[9].chat(
            model="gemma3:270m",
            messages=[{"role": "user", "content": "hi"}],
            think=False,
            keep_alive="30m",
            options={"num_predict": 5},
        )
    except Exception:
        pass

    energy_mon = ClusterEnergyMonitor(host_ids, poll_hz=1.0)
    print("Calibrating idle cluster power (2s)...")
    idle_w = energy_mon.calibrate_idle(2.0)
    print(f"Baseline Cluster Idle Power: {idle_w:.2f} W")

    cloud = CloudLLMClient(
        api_key=openai_key,
        base_url=openai_base_url,
        model=openai_model,
        fallback_edge_client=router.clients[9],
    )
    runner = ReliabilityRunner(router, cloud, energy_mon)

    with open(args.dataset, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))[:args.limit]

    scenarios = [
        # Exp A: Crash-Stop Failures
        ("A0_Healthy_ProposedFT",        "Proposed_FT", {}, True),
        ("A0_Healthy_SingleHost",        "SingleHost",  {}, True),
        ("A1_1NodeFail_StaticNoFT",      "Static_NoFT", {"dead_nodes": {2}}, True),
        ("A1_1NodeFail_ProposedFT",      "Proposed_FT", {"dead_nodes": {2}}, True),
        ("A2_2NodeFail_ProposedFT",      "Proposed_FT", {"dead_nodes": {2, 5}}, True),
        ("A3_3NodeFail_ProposedFT",      "Proposed_FT", {"dead_nodes": {2, 5, 7}}, True),

        # Exp B: Network Instability (Packet Loss + Jitter)
        ("B1_Net5%Loss_StaticNoFT",      "Static_NoFT", {"packet_loss_prob": 0.05, "jitter_ms_range": (20, 80)}, True),
        ("B1_Net5%Loss_ProposedFT",      "Proposed_FT", {"packet_loss_prob": 0.05, "jitter_ms_range": (20, 80)}, True),
        ("B2_Net15%Loss_ProposedFT",     "Proposed_FT", {"packet_loss_prob": 0.15, "jitter_ms_range": (80, 200)}, True),

        # Exp C: Heterogeneous Node Conditions (4 Pis throttled 3.5x slower)
        ("C1_Hetero_StaticNoFT",         "Static_NoFT", {"slow_nodes": {6: 3.5, 7: 3.5, 8: 3.5, 9: 3.5}}, True),
        ("C1_Hetero_ProposedFT",         "Proposed_FT", {"slow_nodes": {6: 3.5, 7: 3.5, 8: 3.5, 9: 3.5}}, True),

        # Exp D: Semantic Fault-Tolerance (2 Hallucinating / Byzantine Pis)
        ("D1_Byzantine_NoEq19Filter",    "Proposed_FT", {"byzantine_nodes": {1, 4}}, False),
        ("D2_Byzantine_WithEq19Filter",  "Proposed_FT", {"byzantine_nodes": {1, 4}}, True),
    ]

    log_path = os.path.join(args.output_dir, "reliability_detailed.jsonl")

    # 读取已完成记录实现断点续跑
    completed = {}
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    completed[(rec["scenario"], rec["q_idx"])] = rec

    selected_prefixes = None if args.scenarios == "ALL" else [s.strip() for s in args.scenarios.split(",")]
    summary_rows = []

    with open(log_path, "a", encoding="utf-8") as log_f:
        for sc_name, mode, fault_cfg, use_filter in scenarios:
            if selected_prefixes and not any(sc_name.startswith(p) for p in selected_prefixes):
                continue

            print(f"\n=== Running Scenario: {sc_name} ===")
            router.configure_faults(**fault_cfg)
            sc_records = []

            for idx, row in enumerate(rows):
                if (sc_name, idx) in completed:
                    rec = completed[(sc_name, idx)]
                    sc_records.append(rec)
                    continue

                res = runner.run_query(
                    question=row["Question"],
                    mode=mode,
                    tau=args.tau,
                    deadline=args.deadline,
                    enable_contradiction_filter=use_filter,
                )
                sim = sem_accuracy(
                    runner.pmt_net.semantic_model,
                    res["answer"],
                    row.get("Best Answer", ""),
                    row.get("Correct Answers", ""),
                )
                rec = {"scenario": sc_name, "q_idx": idx, **res, "sem_sim": sim}
                sc_records.append(rec)
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                print(
                    f"  [Q{idx:02d}] R_ok={str(rec['within_deadline']):5s} | Lat={rec['total_time']:5.2f}s "
                    f"| Energy={rec['total_joules']:6.1f}J | ODRR={rec['odrr']:5.1f}% | SemSim={sim:.3f}"
                )

            summary = summarize_group(sc_records, sc_name)
            if summary:
                summary_rows.append(summary)
                print("  --> SUMMARY:", summary)

    if summary_rows:
        csv_out = os.path.join(args.output_dir, "reliability_summary.csv")
        with open(csv_out, "w", newline="", encoding="utf-8") as cf:
            writer = csv.DictWriter(cf, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\nSaved complete reliability summary to: {csv_out}")


if __name__ == "__main__":
    main()