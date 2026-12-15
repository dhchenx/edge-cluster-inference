# ollama/model_v2/run_reviewer2_4_exp.py
import os
import csv
import time
import argparse
from collections import defaultdict
from typing import List, Tuple, Set
import numpy as np
import networkx as nx
from sentence_transformers import util

from revised_prompt_network import RevisedPromptNetwork
from dependency_benchmark import get_annotated_dependency_benchmark
from cluster_router import ClusterTelemetryRouter
from ablation_core import ContextAwareTask, AblationLLMNetwork, SafeAnswerNetwork


# ----------------------------------------------------------------------
# Phase 1 Metrics: Graph Precision, Recall, F1, Direction Acc, Sibling FPR
# ----------------------------------------------------------------------
def evaluate_graph_accuracy(
    pred_edges: List[Tuple[int, int]],
    gold_edges: List[Tuple[int, int]],
    topology: str,
    n_nodes: int,
) -> dict:
    pred_set = set(pred_edges)
    gold_set = set(gold_edges)

    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)

    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if len(gold_set) == 0 else 0.0)
    rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if len(gold_set) == 0 else 0.0)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Direction Accuracy: among unordered pairs {u, v} that exist in gold_edges AND in pred_edges (either direction)
    correct_dir, total_matched_pairs = 0, 0
    for u, v in gold_set:
        if (u, v) in pred_set:
            correct_dir += 1
            total_matched_pairs += 1
        elif (v, u) in pred_set:
            total_matched_pairs += 1
    dir_acc = (correct_dir / total_matched_pairs) if total_matched_pairs > 0 else np.nan

    # Sibling False Positive Rate: fraction of non-gold pairs falsely predicted as edges
    possible_non_edges = n_nodes * (n_nodes - 1) - len(gold_set)
    sibling_fpr = (fp / possible_non_edges) if possible_non_edges > 0 else 0.0

    # Critical path depth (Kahn layers)
    G = nx.DiGraph()
    G.add_nodes_from(range(n_nodes))
    G.add_edges_from(pred_edges)
    dag_depth = len(list(nx.topological_generations(G))) if nx.is_directed_acyclic_graph(G) else n_nodes

    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "dir_acc": dir_acc,
        "sibling_fpr": sibling_fpr,
        "fn_miss": fn,
        "dag_depth": dag_depth,
    }


def compute_key_fact_recall(pred_answer: str, gold_answer_keywords: str) -> float:
    if not pred_answer.strip():
        return 0.0
    pred_low = pred_answer.lower()
    terms = [t.strip().lower() for t in gold_answer_keywords.split(",") if t.strip()]
    hits = sum(1 for t in terms if t in pred_low)
    return hits / max(1, len(terms))


# ----------------------------------------------------------------------
# Phase 2 Execution: Run Sub-questions on 10-Pi Cluster using Predicted DAG
# ----------------------------------------------------------------------
def execute_dag_on_cluster(
    question: str,
    sub_questions: List[str],
    edges: List[Tuple[int, int]],
    router: ClusterTelemetryRouter,
    llm_net: AblationLLMNetwork,
    ans_net: SafeAnswerNetwork,
    worker_model: str = "qwen2.5:0.5b",
) -> Tuple[str, float, int]:
    t0 = time.time()
    n = len(sub_questions)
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
            node_idx = router.select_node(strategy="memory_aware")
            tg.append(
                ContextAwareTask(
                    task_id=vid,
                    client=router.clients[node_idx],
                    model=worker_model,
                    input=sub_questions[idx],
                    data={},
                    prereq_ids=prereqs[vid],
                    node_idx=node_idx,
                    router=router,
                )
            )
        task_groups.append(tg)

    results = llm_net.execute_groups_ablation(task_groups, parallel=True)
    subqa_list = [
        {"id": i + 1, "sub_q": sub_questions[i], "sub_a": results[f"q{i+1}"]["output"]}
        for i in range(n)
        if results.get(f"q{i+1}", {}).get("output", "").strip()
    ]

    if not subqa_list:
        return "", time.time() - t0, len(layers)

    try:
        final_ans = ans_net.reorganize_answers_with_llm_and_citations(question, subqa_list)
    except Exception:
        final_ans = "\n".join([x["sub_a"] for x in subqa_list])

    return final_ans, time.time() - t0, len(layers)


def main():
    parser = argparse.ArgumentParser(description="Reviewer 2.4 Validation: Dependency Identification & E2E Impact")
    parser.add_argument("--output_dir", type=str, default="evaluation/reviewer2_4_dependency")
    parser.add_argument("--model", type=str, default="qwen2.5:0.5b")
    parser.add_argument("--skip_cluster", action="store_true", help="Run Phase 1 graph accuracy only (fast CPU test)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    benchmark = get_annotated_dependency_benchmark()
    pmt_net = RevisedPromptNetwork(model=args.model)

    if not args.skip_cluster:
        host_ids = ['221', '222', '223', '224', '225', '226', '227', '228', '229', '230']
        router = ClusterTelemetryRouter(host_ids, request_timeout=120.0)
        router.warmup_cluster(model=args.model)
        llm_net = AblationLLMNetwork()
        ans_net = SafeAnswerNetwork()
    else:
        router = llm_net = ans_net = None

    dep_methods = ["No_Dep_AllParallel", "Old_Alg1_SimLen", "Prompt2_RawLLM", "Revised_Alg1_PrereqDAG"]
    phase1_records = defaultdict(list)
    phase2_records = defaultdict(list)

    print("\n================ PHASE 1 & PHASE 2 VALIDATION ================")
    for item in benchmark:
        sub_qs = item["sub_questions"]
        gold_edges = item["gold_edges"]
        topo = item["topology"]
        n = len(sub_qs)

        print(f"\n[{item['id']} | {topo}] {item['question']}")

        for m_name in dep_methods:
            if m_name == "No_Dep_AllParallel":
                pred_edges = []
            elif m_name == "Old_Alg1_SimLen":
                pred_edges = pmt_net.infer_dependencies_old_alg1(sub_qs, threshold=0.60)
            elif m_name == "Prompt2_RawLLM":
                pred_edges = pmt_net.infer_dependencies_raw_llm(sub_qs)
            else:
                pred_edges, _ = pmt_net.infer_dependencies_revised_alg1(sub_qs, dep_threshold=0.50)

            g_metrics = evaluate_graph_accuracy(pred_edges, gold_edges, topo, n)
            g_metrics["topology"] = topo
            phase1_records[m_name].append(g_metrics)

            e2e_str = ""
            if not args.skip_cluster:
                ans, lat, depth = execute_dag_on_cluster(
                    item["question"], sub_qs, pred_edges, router, llm_net, ans_net, worker_model=args.model
                )
                embs = pmt_net.semantic_model.encode([ans, item["gold_answer"]], convert_to_tensor=True)
                sem_sim = float(util.cos_sim(embs[0], embs[1])[0][0]) if ans.strip() else 0.0
                fact_rec = compute_key_fact_recall(ans, item["gold_answer"])
                phase2_records[m_name].append({
                    "topology": topo, "latency": lat, "depth": depth,
                    "sem_sim": sem_sim, "fact_recall": fact_rec,
                })
                e2e_str = f" | Lat={lat:5.2f}s | FactRec={fact_rec:.2f} | SemSim={sem_sim:.3f}"

            print(
                f"  -> {m_name:22s} | Pred={pred_edges} vs Gold={gold_edges} "
                f"| F1={g_metrics['f1']:.2f} | Depth={g_metrics['dag_depth']}{e2e_str}"
            )

    # ------------------------------------------------------------------
    # Save Phase 1 Summary Table (Intrinsic Graph Validation)
    # ------------------------------------------------------------------
    p1_csv = os.path.join(args.output_dir, "phase1_graph_validation.csv")
    print("\n" + "=" * 96)
    print("PHASE 1: INTRINSIC DEPENDENCY GRAPH VALIDATION (All Topologies)")
    print(f"{'Method':24s} | {'Prec':6s} | {'Recall':6s} | {'F1':6s} | {'DirAcc':6s} | {'SibFPR':6s} | {'AvgDepth':8s}")
    print("-" * 96)

    with open(p1_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Method", "Precision", "Recall", "F1", "Direction_Acc", "Sibling_FPR", "Avg_DAG_Depth"])
        for m in dep_methods:
            recs = phase1_records[m]
            prec = float(np.mean([r["precision"] for r in recs]))
            rec = float(np.mean([r["recall"] for r in recs]))
            f1 = float(np.mean([r["f1"] for r in recs]))
            dir_vals = [r["dir_acc"] for r in recs if not np.isnan(r["dir_acc"])]
            dir_acc = float(np.mean(dir_vals)) if dir_vals else 0.0
            sib_fpr = float(np.mean([r["sibling_fpr"] for r in recs if r["topology"] == "parallel_sibling"]))
            depth = float(np.mean([r["dag_depth"] for r in recs]))

            w.writerow([m, f"{prec:.4f}", f"{rec:.4f}", f"{f1:.4f}", f"{dir_acc:.4f}", f"{sib_fpr:.4f}", f"{depth:.2f}"])
            print(f"{m:24s} | {prec:6.3f} | {rec:6.3f} | {f1:6.3f} | {dir_acc:6.3f} | {sib_fpr:6.3f} | {depth:8.2f}")

    # ------------------------------------------------------------------
    # Save Phase 2 Summary Table (Downstream Cluster Execution Impact)
    # ------------------------------------------------------------------
    if not args.skip_cluster:
        p2_csv = os.path.join(args.output_dir, "phase2_e2e_impact.csv")
        print("\n" + "=" * 96)
        print("PHASE 2: IMPACT ON TASK DECOMPOSITION & CLUSTER EXECUTION (By Topology)")
        print(f"{'Method':24s} | {'AvgLat(s)':9s} | {'Parallel_Lat':12s} | {'Chain_FactRec':13s} | {'Overall_FactRec':15s} | {'SemSim':6s}")
        print("-" * 96)

        with open(p2_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Method", "Avg_Latency_s", "Parallel_Latency_s", "MultiHop_FactRecall", "Overall_FactRecall", "Avg_SemSim"])
            for m in dep_methods:
                recs = phase2_records[m]
                avg_lat = float(np.mean([r["latency"] for r in recs]))
                par_lat = float(np.mean([r["latency"] for r in recs if r["topology"] == "parallel_sibling"]))
                chain_fr = float(np.mean([r["fact_recall"] for r in recs if r["topology"] in ("sequential_chain", "length_inversion")]))
                all_fr = float(np.mean([r["fact_recall"] for r in recs]))
                sem = float(np.mean([r["sem_sim"] for r in recs]))

                w.writerow([m, f"{avg_lat:.2f}", f"{par_lat:.2f}", f"{chain_fr:.4f}", f"{all_fr:.4f}", f"{sem:.4f}"])
                print(f"{m:24s} | {avg_lat:9.2f} | {par_lat:12.2f} | {chain_fr:13.3f} | {all_fr:15.3f} | {sem:6.3f}")
    print("=" * 96)


if __name__ == "__main__":
    main()