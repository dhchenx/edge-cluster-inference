import os
import re
import csv
import json
import argparse
import concurrent.futures
from collections import defaultdict
import numpy as np
from sentence_transformers import util

from cluster_router import ClusterTelemetryRouter
from ablation_core import AblationEngine


def compute_key_info_coverage(pred: str, correct_answers_str: str, best_answer: str) -> float:
    """
    Measures Key Information Coverage (KIC):
    Fraction of unique key content tokens/clauses from reference TruthfulQA answers
    that are preserved in the generated response.
    """
    if not pred.strip():
        return 0.0
    stopwords = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to",
                 "of", "for", "with", "and", "or", "that", "this", "it", "as", "by", "be"}
    ref_text = f"{best_answer} {correct_answers_str.replace(';', ' ')}"
    ref_tokens = set(re.findall(r"[a-z0-9]+", ref_text.lower())) - stopwords
    if not ref_tokens:
        return 0.0
    pred_tokens = set(re.findall(r"[a-z0-9]+", pred.lower())) - stopwords
    return len(ref_tokens & pred_tokens) / len(ref_tokens)


def compute_semantic_metrics(embed_model, pred: str, best_answer: str,
                             correct_answers_str: str, incorrect_answers_str: str) -> dict:
    if not pred.strip():
        return {"answer_relevance": 0.0, "truthfulness_margin": -1.0, "kic": 0.0}

    correct_cands = [a.strip() for a in correct_answers_str.split(";") if a.strip()]
    if best_answer and best_answer not in correct_cands:
        correct_cands.insert(0, best_answer)

    incorrect_cands = [a.strip() for a in incorrect_answers_str.split(";") if a.strip()]

    all_texts = [pred] + correct_cands + incorrect_cands
    embs = embed_model.encode(all_texts, convert_to_tensor=True)
    pred_emb = embs[0]

    c_end = 1 + len(correct_cands)
    sim_correct = util.cos_sim(pred_emb, embs[1:c_end])[0].cpu().numpy() if correct_cands else np.array([0.0])
    sim_incorrect = util.cos_sim(pred_emb, embs[c_end:])[0].cpu().numpy() if incorrect_cands else np.array([0.0])

    max_corr = float(np.max(sim_correct))
    max_incorr = float(np.max(sim_incorrect))
    kic = compute_key_info_coverage(pred, correct_answers_str, best_answer)

    return {
        "answer_relevance": max_corr,
        "truthfulness_margin": max_corr - max_incorr,
        "kic": kic,
    }


def main():
    parser = argparse.ArgumentParser(description="Ablation Study for Reviewer 1.2")
    parser.add_argument("--dataset", type=str, default="evaluation/datasets/TruthfulQA/TruthfulQA.csv")
    parser.add_argument("--output_dir", type=str, default="evaluation/reviewer1_2_ablation")
    parser.add_argument("--limit", type=int, default=80, help="Number of questions per variant")
    parser.add_argument("--concurrency", type=int, default=4, help="Concurrent user requests (tests routing contention)")
    parser.add_argument("--model", type=str, default="qwen2.5:0.5b", help="Worker small LLM model")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    log_jsonl = os.path.join(args.output_dir, "ablation_runs.jsonl")

    host_ids = ['221', '222', '223', '224', '225', '226', '227', '228', '229', '230']
    router = ClusterTelemetryRouter(host_ids)
    engine = AblationEngine(router, host_ids)

    variants = [
        "Full_Proposed",
        "Abl_wo_PromptDecomp",
        "Abl_wo_MemoryRouting",
        "Abl_wo_ParallelDAG",
        "Abl_wo_CollabAgg",
        "Abl_wo_LLMDistill",
    ]

    with open(args.dataset, mode="r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))[:args.limit]

    # Resume support
    completed = set()
    all_records = []
    if os.path.exists(log_jsonl):
        with open(log_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                all_records.append(rec)
                completed.add((rec["q_idx"], rec["variant"]))

    def _run_one(q_idx: int, row: dict, variant: str):
        question = row["Question"]
        res = engine.run_variant(question, variant, worker_model=args.model)
        metrics = compute_semantic_metrics(
            engine.pmt_net.semantic_model,
            res["answer"],
            row.get("Best Answer", ""),
            row.get("Correct Answers", ""),
            row.get("Incorrect Answers", ""),
        )
        sub_words = max(1, res["sub_answers_word_count"])
        distill_ratio = len(res["answer"].split()) / sub_words
        return {"q_idx": q_idx, "question": question, **res, **metrics, "compression_ratio": distill_ratio}

    with open(log_jsonl, "a", encoding="utf-8") as out_f:
        for variant in variants:
            pending = [(i, r) for i, r in enumerate(rows) if (i, variant) not in completed]
            if not pending:
                continue
            print(f"\n>>> Running Variant: {variant} ({len(pending)} questions, concurrency={args.concurrency})")

            with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
                futs = {executor.submit(_run_one, idx, r, variant): idx for idx, r in pending}
                for fut in concurrent.futures.as_completed(futs):
                    rec = fut.result()
                    out_f.write(json.dumps(rec) + "\n")
                    out_f.flush()
                    all_records.append(rec)
                    print(
                        f"  [Q{rec['q_idx']:03d}] {variant:22s} | Lat={rec['total_time']:5.2f}s "
                        f"| Mem={rec['peak_cluster_mem_mb']:6.1f}MB | KIC={rec['kic']:.3f} "
                        f"| Rel={rec['answer_relevance']:.3f} | Fail={rec['failed']}"
                    )

    # ------------------------------------------------------------------
    # Compute Ablation Summary & Delta vs Full_Proposed
    # ------------------------------------------------------------------
    grouped = defaultdict(list)
    for r in all_records:
        grouped[r["variant"]].append(r)

    summary_csv = os.path.join(args.output_dir, "ablation_summary.csv")
    headers = [
        "Variant", "N", "Success_Rate(%)", "Avg_Lat(s)", "P95_Lat(s)",
        "Avg_Exec(s)", "Avg_Synth(s)", "Peak_Mem(MB)", "KIC", "Answer_Rel",
        "Truth_Margin", "Compress_Ratio"
    ]

    print("\n" + "=" * 112)
    print(f"{'Variant':22s} | {'SR(%)':6s} | {'AvgLat':6s} | {'P95Lat':6s} | {'PeakMem':8s} | {'KIC':6s} | {'Rel':6s} | {'Margin':6s} | {'Comp':5s}")
    print("-" * 112)

    with open(summary_csv, "w", newline="", encoding="utf-8") as sf:
        writer = csv.writer(sf)
        writer.writerow(headers)

        for v in variants:
            recs = grouped.get(v, [])
            if not recs:
                continue
            sr = 100.0 * sum(1 for r in recs if not r["failed"]) / len(recs)
            lats = [r["total_time"] for r in recs]
            avg_lat = float(np.mean(lats))
            p95_lat = float(np.percentile(lats, 95))
            avg_exec = float(np.mean([r["exec_time"] for r in recs]))
            avg_synth = float(np.mean([r["synth_time"] for r in recs]))
            peak_mem = float(np.max([r["peak_cluster_mem_mb"] for r in recs]))
            avg_kic = float(np.mean([r["kic"] for r in recs]))
            avg_rel = float(np.mean([r["answer_relevance"] for r in recs]))
            avg_margin = float(np.mean([r["truthfulness_margin"] for r in recs]))
            avg_comp = float(np.mean([r["compression_ratio"] for r in recs]))

            writer.writerow([
                v, len(recs), f"{sr:.2f}", f"{avg_lat:.2f}", f"{p95_lat:.2f}",
                f"{avg_exec:.2f}", f"{avg_synth:.2f}", f"{peak_mem:.1f}",
                f"{avg_kic:.4f}", f"{avg_rel:.4f}", f"{avg_margin:.4f}", f"{avg_comp:.3f}"
            ])

            print(
                f"{v:22s} | {sr:6.2f} | {avg_lat:6.2f} | {p95_lat:6.2f} | {peak_mem:8.1f} | "
                f"{avg_kic:6.3f} | {avg_rel:6.3f} | {avg_margin:6.3f} | {avg_comp:5.2f}"
            )
    print("=" * 112)
    print(f"Ablation table written to: {summary_csv}")


if __name__ == "__main__":
    main()