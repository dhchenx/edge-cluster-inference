# ollama/model_v2/workload_loader.py
import os
import json
import random
import numpy as np
from typing import List, Dict, Any


def _builtin_fallback_samples() -> Dict[str, List[Dict[str, Any]]]:
    """
    Built-in multi-domain benchmark samples so experiments run immediately
    even without HuggingFace internet access or local dataset downloads.
    """
    return {
        "HotpotQA": [
            {
                "task_type": "HotpotQA",
                "question": "Were Scott Derrickson and Ed Wood of the same nationality?",
                "context": "Scott Derrickson is an American director, screenwriter and producer. Edward Davis Wood Jr. was an American filmmaker, actor, and writer.",
                "abstract": "",
                "gold_answer": "yes",
                "keywords": "yes, American",
            },
            {
                "task_type": "HotpotQA",
                "question": "What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?",
                "context": "Shirley Temple portrayed Corliss Archer in Kiss and Tell (1945). Later, Shirley Temple Black served as United States Ambassador to Ghana and Czechoslovakia, and Chief of Protocol of the United States.",
                "abstract": "",
                "gold_answer": "Chief of Protocol",
                "keywords": "Ambassador, Chief of Protocol, Shirley Temple",
            },
            {
                "task_type": "HotpotQA",
                "question": "Which country is the birthplace of the creator of the Python programming language?",
                "context": "Python was conceived in the late 1980s by Guido van Rossum at Centrum Wiskunde & Informatica in the Netherlands. Guido van Rossum was born in Haarlem.",
                "abstract": "",
                "gold_answer": "Netherlands",
                "keywords": "Netherlands, Guido van Rossum",
            },
            {
                "task_type": "HotpotQA",
                "question": "What is the capital of the country where the 2024 Summer Olympics were held?",
                "context": "The 2024 Summer Olympics were hosted in France. The capital and largest city of France is Paris.",
                "abstract": "",
                "gold_answer": "Paris",
                "keywords": "Paris, France",
            },
            {
                "task_type": "HotpotQA",
                "question": "Both the 1915 theory of general relativity and the 1921 Nobel Prize in Physics are associated with which scientist?",
                "context": "Albert Einstein published his theory of general relativity in 1915 and received the 1921 Nobel Prize in Physics for his services to Theoretical Physics.",
                "abstract": "",
                "gold_answer": "Albert Einstein",
                "keywords": "Albert Einstein",
            },
        ],
        "GSM8K": [
            {
                "task_type": "GSM8K",
                "question": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
                "context": "",
                "abstract": "",
                "gold_answer": "72",
                "keywords": "72",
            },
            {
                "task_type": "GSM8K",
                "question": "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?",
                "context": "",
                "abstract": "",
                "gold_answer": "10",
                "keywords": "10",
            },
            {
                "task_type": "GSM8K",
                "question": "An edge cluster has 10 Raspberry Pi nodes. Each node consumes 6 watts during inference and 2 watts at idle. If 4 nodes run inference for 10 seconds while 6 stay idle, how many total watt-seconds (Joules) does the cluster consume?",
                "context": "",
                "abstract": "",
                "gold_answer": "360",
                "keywords": "360",
            },
            {
                "task_type": "GSM8K",
                "question": "A bookstore sells 15 notebooks at $4 each and 8 pens at $2 each. If a customer pays with a $100 bill, how much change should they receive?",
                "context": "",
                "abstract": "",
                "gold_answer": "24",
                "keywords": "24",
            },
            {
                "task_type": "GSM8K",
                "question": "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day?",
                "context": "",
                "abstract": "",
                "gold_answer": "18",
                "keywords": "18",
            },
        ],
        "MMLU": [
            {
                "task_type": "MMLU",
                "question": "Which scheduling algorithm prevents deadlocks and identifies parallelizable execution layers in a Directed Acyclic Graph (DAG)?\nOptions:\nA. Bubble Sort\nB. Kahn's Topological Sort\nC. Bellman-Ford Algorithm\nD. Naive Round-Robin",
                "context": "",
                "abstract": "",
                "gold_answer": "B",
                "keywords": "B, Kahn, topological",
            },
            {
                "task_type": "MMLU",
                "question": "In clinical oncology, which imaging modality uses non-ionizing magnetic fields and radio waves to detect soft-tissue breast lesions?\nOptions:\nA. Mammography\nB. CT Scan\nC. MRI\nD. PET Scan",
                "context": "",
                "abstract": "",
                "gold_answer": "C",
                "keywords": "C, MRI",
            },
            {
                "task_type": "MMLU",
                "question": "In probability theory, if two events A and B are independent with P(A)=0.4 and P(B)=0.5, what is P(A and B)?\nOptions:\nA. 0.9\nB. 0.2\nC. 0.1\nD. 0.45",
                "context": "",
                "abstract": "",
                "gold_answer": "B",
                "keywords": "B, 0.2",
            },
            {
                "task_type": "MMLU",
                "question": "Which HTTP status code indicates that a request succeeded and a new resource was created?\nOptions:\nA. 200\nB. 201\nC. 404\nD. 503",
                "context": "",
                "abstract": "",
                "gold_answer": "B",
                "keywords": "B, 201",
            },
            {
                "task_type": "MMLU",
                "question": "What does the 'CAP' theorem state a distributed data store cannot simultaneously guarantee all three of?\nOptions:\nA. Consistency, Availability, Partition tolerance\nB. Concurrency, Atomicity, Persistence\nC. Caching, Authentication, Performance\nD. Capacity, Latency, Reliability",
                "context": "",
                "abstract": "",
                "gold_answer": "A",
                "keywords": "A, Consistency, Availability, Partition tolerance",
            },
        ],
        "ContextQA": [
            {
                "task_type": "ContextQA",
                "question": "Based on the attached study, how does multimodal AI fusion affect breast cancer screening sensitivity and false-positive rates?",
                "context": "Multimodal deep learning models combine mammography, ultrasound, and digital pathology slides.",
                "abstract": "In a retrospective evaluation of 4,200 patients, combining mammography and ultrasound features reduced false negatives by 18.4% and increased early DCIS sensitivity from 81.2% to 92.6%. False positives decreased by 11.3% compared to single-modality screening.",
                "gold_answer": "Multimodal AI fusion combining mammography and ultrasound increases sensitivity from 81.2% to 92.6%, reduces false negatives by 18.4%, and lowers false positives by 11.3%.",
                "keywords": "sensitivity, 92.6%, false negatives, 18.4%, false positives, 11.3%, mammography, ultrasound",
            },
            {
                "task_type": "ContextQA",
                "question": "According to the attached edge deployment report, why should quantization and memory-aware routing be paired on ARM SBC clusters?",
                "context": "Edge clusters built on Raspberry Pi 5 boards share LPDDR4X memory bandwidth across four Cortex-A76 cores.",
                "abstract": "Running unquantized FP16 models causes swap thrashing once resident memory exceeds 6.5 GB, increasing P99 latency by 4.8x. Using Q4_K_M quantization keeps resident footprints under 1 GB per small LLM, while memory-aware routing prevents concurrent weight reloads across nodes.",
                "gold_answer": "Q4_K_M quantization keeps model footprints under 1 GB to avoid swap thrashing above 6.5 GB, and memory-aware routing avoids concurrent weight reloads and P99 latency spikes.",
                "keywords": "Q4_K_M, swap thrashing, 6.5 GB, memory-aware routing, P99 latency",
            },
            {
                "task_type": "ContextQA",
                "question": "From the attached clinical guidelines, what are the key criteria for differentiating Type 1 and Type 2 diabetes management?",
                "context": "Diabetes mellitus management requires distinguishing autoimmune beta-cell destruction from insulin resistance.",
                "abstract": "Type 1 diabetes presents with absolute insulin deficiency and islet autoantibodies, requiring lifelong exogenous insulin therapy and continuous glucose monitoring. Type 2 diabetes is initially managed with lifestyle modification, metformin, and GLP-1 receptor agonists to improve insulin sensitivity.",
                "gold_answer": "Type 1 involves absolute insulin deficiency and autoantibodies requiring lifelong insulin and CGM, whereas Type 2 involves insulin resistance managed with lifestyle changes, metformin, and GLP-1 agonists.",
                "keywords": "insulin deficiency, autoantibodies, insulin therapy, insulin resistance, metformin, GLP-1",
            },
            {
                "task_type": "ContextQA",
                "question": "Summarizing the attached telemetry log analysis, what causes thermal throttling in PoE-powered Raspberry Pi clusters and how is it mitigated?",
                "context": "Continuous LLM token generation keeps all four ARM cores at 95-100% utilization.",
                "abstract": "Without active cooling or load distribution, SoC temperatures cross 80C within 90 seconds, triggering clock throttling from 2.4 GHz down to 1.5 GHz. Distributing sub-questions across idle PoE nodes keeps peak temperatures below 64C and cuts per-query energy consumption by 58%.",
                "gold_answer": "Sustained 100% CPU load drives SoC temperatures past 80C, throttling clocks from 2.4 to 1.5 GHz; distributing tasks across idle nodes keeps temperatures under 64C and cuts energy by 58%.",
                "keywords": "80C, 2.4 GHz, 1.5 GHz, distributing, 64C, 58%",
            },
        ],
    }


def load_diverse_datasets(limit_per_task: int = 10, use_hf: bool = False, seed: int = 42) -> Dict[str, List[Dict[str, Any]]]:
    """
    Loads diverse tasks across 4 domains: HotpotQA, GSM8K, MMLU, ContextQA.
    If use_hf=True and HuggingFace `datasets` is installed, downloads real datasets;
    otherwise uses/expands the built-in multi-domain suite reliably.
    """
    random.seed(seed)
    data = _builtin_fallback_samples()

    if use_hf:
        try:
            from datasets import load_dataset

            # 1. HotpotQA
            hp = load_dataset("hotpot_qa", "distractor", split=f"validation[:{limit_per_task}]")
            data["HotpotQA"] = []
            for row in hp:
                ctx_text = " ".join(" ".join(s) for s in row["context"]["sentences"][:2])
                data["HotpotQA"].append({
                    "task_type": "HotpotQA",
                    "question": row["question"],
                    "context": ctx_text[:900],
                    "abstract": "",
                    "gold_answer": row["answer"],
                    "keywords": row["answer"],
                })

            # 2. GSM8K
            gsm = load_dataset("gsm8k", "main", split=f"test[:{limit_per_task}]")
            data["GSM8K"] = []
            for row in gsm:
                final_num = row["answer"].split("####")[-1].strip().replace(",", "")
                data["GSM8K"].append({
                    "task_type": "GSM8K",
                    "question": row["question"],
                    "context": "",
                    "abstract": "",
                    "gold_answer": final_num,
                    "keywords": final_num,
                })

            # 3. MMLU (college_computer_science / clinical_knowledge)
            mmlu = load_dataset("cais/mmlu", "college_computer_science", split=f"test[:{limit_per_task}]")
            letters = ["A", "B", "C", "D"]
            data["MMLU"] = []
            for row in mmlu:
                opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(row["choices"]))
                ans_letter = letters[row["answer"]]
                data["MMLU"].append({
                    "task_type": "MMLU",
                    "question": f"{row['question']}\nOptions:\n{opts}",
                    "context": "",
                    "abstract": "",
                    "gold_answer": ans_letter,
                    "keywords": f"{ans_letter}, {row['choices'][row['answer']]}",
                })

            # 4. PubMedQA (Context + Abstract QA: PI={Q, C, A})
            pmqa = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split=f"train[:{limit_per_task}]")
            data["ContextQA"] = []
            for row in pmqa:
                ctxs = " ".join(row["context"]["contexts"])
                data["ContextQA"].append({
                    "task_type": "ContextQA",
                    "question": row["question"],
                    "context": ctxs[:700],
                    "abstract": row["long_answer"][:700],
                    "gold_answer": row["long_answer"],
                    "keywords": f"{row['final_decision']}, " + " ".join(row["long_answer"].split()[:12]),
                })
            print("Successfully loaded real HuggingFace datasets (HotpotQA, GSM8K, MMLU, PubMedQA).")
        except Exception as e:
            print(f"[Info] Using built-in multi-domain benchmark suite (HF load skipped: {e}).")

    # Trim or cycle to requested limit
    trimmed = {}
    for k, items in data.items():
        trimmed[k] = items[:limit_per_task]
    return trimmed


def generate_workload_trace(
    datasets_dict: Dict[str, List[Dict[str, Any]]],
    total_requests: int = 24,
    pattern: str = "bursty",
    lam_steady: float = 0.25,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Generates a realistic interleaved edge workload trace:
    - 'steady': Poisson arrival process with rate lambda (req/s)
    - 'bursty': Alternating calm periods and 4-request flash-crowd bursts
    """
    rng = np.random.default_rng(seed)
    pool = []
    for items in datasets_dict.values():
        pool.extend(items)

    trace = []
    t_offset = 0.0
    for idx in range(total_requests):
        item = dict(pool[idx % len(pool)])
        if pattern == "steady":
            if idx > 0:
                t_offset += float(rng.exponential(1.0 / lam_steady))
        elif pattern == "bursty":
            # Every 4 requests form a simultaneous burst, separated by 8-second gaps
            if idx > 0 and idx % 4 == 0:
                t_offset += 8.0
            elif idx > 0:
                t_offset += float(rng.uniform(0.05, 0.25))  # flash-crowd burst
        item["req_id"] = idx
        item["arrival_offset_s"] = round(t_offset, 3)
        trace.append(item)

    return trace