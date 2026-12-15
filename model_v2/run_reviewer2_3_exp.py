# ollama/model_v2/run_reviewer2_3_exp.py
import os
import sys
import csv
import json
import time
import argparse
import numpy as np
import matplotlib.pyplot as plt
from sentence_transformers import util

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../.."))
# 移除排在 site-packages 前面的根目录（防止本地 ollama/ 文件夹遮蔽官方 ollama 包）
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != PROJECT_ROOT]
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
sys.path.append(PROJECT_ROOT)

from cluster_router import CloudLLMClient
from reliability_suite import ClusterEnergyMonitor
from eq10_policy_router import Eq10MultiObjectiveRouter, Eq10ExperimentRunner, ClusterCrashError


# ======================================================================
# HARDCODED CLOUD LLM CONFIGURATION (Paste your sk-ws-... key below)
# ======================================================================
HARDCODED_API_KEY ='{YOUR API KEY}'
HARDCODED_BASE_URL = "https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1"
HARDCODED_MODEL = "qwen4-max"


class Qwen4CloudClient(CloudLLMClient):
    """
    Extends CloudLLMClient to handle Qwen4-Max's default thinking mode:
    Tries disabling thinking for fast, concise edge-offload responses;
    falls back to a larger max_tokens=1024 budget if thinking is enforced.
    """
    def chat(self, prompt: str, temperature: float = 0.2):
        if not self.use_real_api:
            return super().chat(prompt, temperature=temperature)

        t0 = time.time()
        try:
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=256,
                    extra_body={"enable_thinking": False},
                )
            except Exception:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=1024,
                )
            text = resp.choices[0].message.content or ""
            tokens = resp.usage.total_tokens if resp.usage else len(text.split())
            return text, time.time() - t0, tokens
        except Exception as e:
            return f"[CLOUD_API_ERROR: {e}]", time.time() - t0, 0


def eval_inference_loss(embed_model, pred: str, best_ans: str, corr_str: str) -> float:
    """Computes empirical inference loss L = 1 - max_correct_SemSim in [0, 1]."""
    if not pred or not pred.strip():
        return 1.0
    cands = [a.strip() for a in corr_str.split(";") if a.strip()]
    if best_ans and best_ans not in cands:
        cands.insert(0, best_ans)
    if not cands:
        return 0.5
    embs = embed_model.encode([pred] + cands, convert_to_tensor=True)
    sim = float(np.max(util.cos_sim(embs[0], embs[1:])[0].cpu().numpy()))
    return round(float(np.clip(1.0 - sim, 0.0, 1.0)), 4)


def compute_pareto_mask(rows: list) -> list:
    n = len(rows)
    is_pareto = [True] * n
    keys = ["Avg_Loss", "Avg_Comm_KB", "Avg_Energy_J", "Avg_Latency_s"]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if all(rows[j][k] <= rows[i][k] for k in keys) and any(rows[j][k] < rows[i][k] for k in keys):
                is_pareto[i] = False
                break
    return is_pareto


def plot_sensitivity_and_pareto(oat_rows: list, pareto_rows: list, out_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    sweeps = [
        ("lambda_l", r"$\lambda_l$ (Communication Weight)"),
        ("lambda_E", r"$\lambda_E$ (Energy Weight)"),
        ("lambda_tau", r"$\lambda_\tau$ (Latency Weight)"),
    ]

    for ax, (sweep_key, xlabel) in zip(axes, sweeps):
        sub = sorted([r for r in oat_rows if r["Sweep_Axis"] == sweep_key], key=lambda x: x["Sweep_Val"])
        if not sub:
            continue
        xs = [r["Sweep_Val"] for r in sub]
        ax.plot(xs, [r["Avg_Loss"] for r in sub], marker="o", label="Inference Loss (1-SemSim)")
        ax.plot(xs, [r["Avg_Latency_s"] / 20.0 for r in sub], marker="s", label="Norm. Latency (s/20)")
        ax.plot(xs, [r["Avg_Energy_J"] / 500.0 for r in sub], marker="^", label="Norm. Energy (J/500)")
        ax.plot(xs, [1.0 - r["ODRR%"] / 100.0 for r in sub], marker="d", linestyle="--", label="Cloud Offload Ratio")
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("Normalized Metric / Ratio", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "rev2_3_sensitivity_curves.png"), dpi=300)
    plt.close()

    if pareto_rows:
        plt.figure(figsize=(7.5, 5.5))
        for r in pareto_rows:
            color = "crimson" if r.get("Pareto_Optimal") else "steelblue"
            marker = "*" if r.get("Pareto_Optimal") else "o"
            size = max(60, r["Avg_Energy_J"] * 0.4)
            plt.scatter(r["Avg_Latency_s"], 1.0 - r["Avg_Loss"], s=size, c=color, marker=marker, alpha=0.85, edgecolors="k")
            plt.annotate(r["Regime"], (r["Avg_Latency_s"], 1.0 - r["Avg_Loss"]), fontsize=8, xytext=(5, 4), textcoords="offset points")

        plt.xlabel("Average End-to-End Latency (s)", fontsize=11)
        plt.ylabel("Answer Accuracy Proxy (SemSim = 1 - Loss)", fontsize=11)
        plt.title("Equation (10) Multi-Objective Pareto Trade-off (Bubble Size = Energy J)", fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "rev2_3_pareto_frontier.png"), dpi=300)
        plt.close()


def main():
    parser = argparse.ArgumentParser(description="Reviewer 2.3: Eq.(10) Rationale & Lambda Sensitivity Analysis")
    parser.add_argument("--dataset", type=str, default="evaluation/datasets/TruthfulQA/TruthfulQA.csv")
    parser.add_argument("--output_dir", type=str, default="evaluation/reviewer2_3_tradeoff")
    parser.add_argument("--limit", type=int, default=8, help="Questions per lambda setting")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    host_ids = ['221', '222', '223', '224', '225', '226', '227', '228', '229', '230']

    api_key = None if HARDCODED_API_KEY == "YOUR_SK_WS_API_KEY" else HARDCODED_API_KEY
    cloud = Qwen4CloudClient(
        api_key=api_key,
        base_url=HARDCODED_BASE_URL,
        model=HARDCODED_MODEL,
        fallback_edge_client=None,
    )

    try:
        router = Eq10MultiObjectiveRouter(host_ids, cloud)
    except ClusterCrashError as e:
        print(f"\n❌ [STARTUP ABORTED]: {e}")
        sys.exit(1)

    cloud.fallback_client = router.clients[9]
    energy_mon = ClusterEnergyMonitor(host_ids, poll_hz=1.0)
    runner = Eq10ExperimentRunner(router, energy_mon)

    with open(args.dataset, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))[:args.limit]

    sweep_values = [0.0, 0.1, 0.3, 0.6, 1.0, 2.5]
    configs = []

    for v in sweep_values:
        configs.append(("OAT", "lambda_l", v, f"OAT_l={v}", v, 0.3, 0.3))
    for v in sweep_values:
        configs.append(("OAT", "lambda_E", v, f"OAT_E={v}", 0.6, v, 0.3))
    for v in sweep_values:
        configs.append(("OAT", "lambda_tau", v, f"OAT_tau={v}", 0.6, 0.3, v))

    regimes = [
        ("R1_Accuracy_First",     0.01, 0.01, 0.01),
        ("R2_Comm_Privacy_First", 2.50, 0.10, 0.10),
        ("R3_Energy_Saving",      0.20, 2.50, 0.10),
        ("R4_Low_Latency",        0.10, 0.10, 2.50),
        ("R5_Balanced_Knee",      0.25, 0.35, 0.50),
        ("R6_Edge_Autonomy",      1.50, 0.50, 0.50),
    ]
    for name, ll, le, lt in regimes:
        configs.append(("PARETO", "regime", 0.0, name, ll, le, lt))

    # Auto-purge corrupted/empty rows from previous crashes while keeping valid OAT runs
    log_jsonl = os.path.join(args.output_dir, "eq10_detailed.jsonl")
    completed = {}
    clean_lines = []
    if os.path.exists(log_jsonl):
        with open(log_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("answer", "").strip() and rec.get("loss", 1.0) < 0.99 and not rec.get("system_failed", False):
                    completed[(rec["cfg_name"], rec["q_idx"])] = rec
                    clean_lines.append(line)
        with open(log_jsonl, "w", encoding="utf-8") as f:
            f.writelines(clean_lines)
        print(f"Loaded {len(completed)} verified clean records from checkpoint (corrupted records auto-purged).")

    oat_summary, pareto_summary = [], []

    try:
        with open(log_jsonl, "a", encoding="utf-8") as out_f:
            for group_type, axis, val, cfg_name, ll, le, lt in configs:
                router.reset_priors()
                print(f"\n>>> Testing {cfg_name} (lambda_l={ll}, lambda_E={le}, lambda_tau={lt})")
                recs = []
                for q_idx, row in enumerate(rows):
                    if (cfg_name, q_idx) in completed:
                        recs.append(completed[(cfg_name, q_idx)])
                        continue

                    res = runner.run_with_lambdas(row["Question"], ll, le, lt)
                    loss = eval_inference_loss(
                        runner.pmt_net.semantic_model, res["answer"],
                        row.get("Best Answer", ""), row.get("Correct Answers", "")
                    )
                    rec = {
                        "group": group_type, "cfg_name": cfg_name, "q_idx": q_idx,
                        "lam_l": ll, "lam_E": le, "lam_tau": lt,
                        "loss": loss, **res,
                    }
                    if rec["answer"].strip() and not rec["system_failed"]:
                        out_f.write(json.dumps(rec) + "\n")
                        out_f.flush()
                    else:
                        print(f"  ⚠️ [WARNING] Q{q_idx} omitted from checkpoint due to empty/failed output.")
                    recs.append(rec)

                if not recs:
                    continue

                total_sub = sum(r["total_subtasks"] for r in recs)
                total_cloud = sum(r["cloud_calls"] for r in recs)
                odrr = 100.0 * (total_sub - total_cloud) / max(1, total_sub)

                row_sum = {
                    "Regime": cfg_name,
                    "Sweep_Axis": axis,
                    "Sweep_Val": val,
                    "lam_l": ll,
                    "lam_E": le,
                    "lam_tau": lt,
                    "Avg_Loss": round(float(np.mean([r["loss"] for r in recs])), 4),
                    "Avg_SemSim": round(1.0 - float(np.mean([r["loss"] for r in recs])), 4),
                    "Avg_Comm_KB": round(float(np.mean([r["comm_kb"] for r in recs])), 3),
                    "Avg_Energy_J": round(float(np.mean([r["energy_j"] for r in recs])), 2),
                    "Avg_Latency_s": round(float(np.mean([r["latency_s"] for r in recs])), 2),
                    "ODRR%": round(odrr, 1),
                    "Pct_270m": round(100.0 * sum(r["tier_counts"]["270m"] for r in recs) / max(1, total_sub), 1),
                    "Pct_0.5b": round(100.0 * sum(r["tier_counts"]["0.5b"] for r in recs) / max(1, total_sub), 1),
                    "Pct_Heavy": round(100.0 * sum(r["tier_counts"]["heavy"] for r in recs) / max(1, total_sub), 1),
                    "Pct_Cloud": round(100.0 * sum(r["tier_counts"]["cloud"] for r in recs) / max(1, total_sub), 1),
                }
                print("  -->", row_sum)
                if group_type == "OAT":
                    oat_summary.append(row_sum)
                else:
                    pareto_summary.append(row_sum)

    except ClusterCrashError as e:
        print(f"\n🔥 [EXPERIMENT ABORTED DUE TO CLUSTER FAILURE]: {e}")
        print("Fix the crashed Raspberry Pi Ollama services and re-run; valid progress has been safely checkpointed.")
        sys.exit(1)

    if pareto_summary:
        p_mask = compute_pareto_mask(pareto_summary)
        for row, flag in zip(pareto_summary, p_mask):
            row["Pareto_Optimal"] = flag

    if oat_summary:
        oat_csv = os.path.join(args.output_dir, "rev2_3_sensitivity_oat.csv")
        with open(oat_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(oat_summary[0].keys()))
            w.writeheader()
            w.writerows(oat_summary)
        print(f"\nSaved OAT Sensitivity CSV to: {oat_csv}")

    if pareto_summary:
        pareto_csv = os.path.join(args.output_dir, "rev2_3_pareto_regimes.csv")
        with open(pareto_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(pareto_summary[0].keys()))
            w.writeheader()
            w.writerows(pareto_summary)
        print(f"Saved Pareto Trade-off CSV to: {pareto_csv}")

    plot_sensitivity_and_pareto(oat_summary, pareto_summary, args.output_dir)
    print(f"Saved Figures to: {args.output_dir}/rev2_3_*.png")


if __name__ == "__main__":
    main()