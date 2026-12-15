# Edge-LLM-Cluster: Reliable Collaborative Inference of Small LLMs in Resource-Aware Edge Clusters

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Hardware](https://img.shields.io/badge/Hardware-11--Node%20RPi5%20Cluster-green.svg)](#hardware--cluster-architecture)
[![Runtime](https://img.shields.io/badge/Runtime-Ollama%20%7C%20Ray%20%7C%20Ansible-orange.svg)](#installation--cluster-deployment)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](#license)

Official implementation of our paper entitled **"Collaborative Inference of Small LLMs with Dynamic Request Routing Strategies in Resource-Aware Edge Clusters"**, which is under review. 

This repository provides a dependable, low-latency distributed inference framework that coordinates small Large Language Models (LLMs) across resource-constrained Raspberry Pi 5 edge clusters, combining **complexity-gated prompt decomposition**, **prerequisite-aware Directed Acyclic Graph (DAG) scheduling**, **multi-objective dynamic request routing**, **cloud–edge hybrid failover**, and **contradiction-resilient response synthesis**.

---

## ✨ Key Highlights

- **Complexity-Gated & Prerequisite-Aware DAG Decomposition (`PromptNetwork`):**  
  Replaces fragile similarity-length heuristics with a prerequisite-aware dependency inference algorithm (Algorithm 1) using referential-cue detection, few-shot LLM voting, parallel sibling suppression, and transitive reduction, coupled with Kahn's topological layering (Algorithm 2). Simple single-hop and arithmetic queries are selectively bypassed to avoid unnecessary orchestration overhead.
- **Multi-Objective Resource-Aware Dynamic Routing:**  
  Continuously balances empirical inference loss, communication payload, PMIC-measured energy, and turnaround latency via tunable Lagrangian weights $(\lambda_l, \lambda_E, \lambda_\tau)$ across heterogeneous model tiers (`gemma3:270m`, `qwen2.5:0.5b`, `llama3.2:1b` / `qwen2.5:1.5b`, and cloud API fallbacks).
- **Fault-Tolerant Edge Execution & Hardware Telemetry:**  
  Integrates live Ollama `/api/ps` memory probing, Raspberry Pi 5 onboard PMIC power/thermal telemetry (`vcgencmd pmic_read_adc`), automatic node quarantine on repeated inference failures, peer edge retries, and probabilistic cloud–edge failover.
- **Centroid Distillation & Semantic Contradiction Pruning (`AnswerNetwork`):**  
  Consolidates parallel sub-answers via `all-MiniLM-L6-v2` semantic clustering, centroid nearest-candidate selection (Eq. 17), citation-preserving distillation, and integer contradiction filtering (Eq. 19) to prune Byzantine or hallucinated outputs.

---

## 🏗️ Hardware & Cluster Architecture

Our experimental testbed (**EB-LLM Cluster**) consists of **1 Master Node** and **10 Worker Nodes** powered via PoE+ and interconnected through two 8-port Gigabit Ethernet switches:

```text
                       +---------------------------------------+
                       |   Master / Controller Node (rp0)      |
                       |   192.168.1.220 (RPi 5, 16 GB RAM)    |
                       |  - PromptNetwork (Gate & DAG Builder) |
                       |  - Multi-Objective Router     |
                       |  - AnswerNetwork|
                       +-------------------+-------------------+
                                           |
                      2 x 8-Port Gigabit PoE Switches
            +------------------------------+------------------------------+
            |                              |                              |
            v                              v                              v
+-----------------------+      +-----------------------+      +-----------------------+
|  Worker rp1 (.221)    | ...  |  Worker rp5 (.225)    | ...  |  Worker rp10 (.230)   |
|  RPi 5 (8 GB RAM)     |      |  RPi 5 (8 GB RAM)     |      |  RPi 5 (8 GB RAM)     |
| - Ollama (:11434)     |      | - Ollama (:11434)     |      | - Ollama (:11434)     |
| - Telemetry (:9101)   |      | - Telemetry (:9101)   |      | - Telemetry (:9101)   |
+-----------------------+      +-----------------------+      +-----------------------+
                                           |
                                           v (Failover when T_e > tau or high loss)
                       +---------------------------------------+
                       |    Optional Cloud LLM API Endpoint    |
                       |   (OpenAI / Qwen4-Max Compatible)     |
                       +---------------------------------------+
```

| Role | Hostname(s) | IP Address(es) | Specs & Services |
| :--- | :--- | :--- | :--- |
| **Controller** | `rp0` | `192.168.1.220` | Raspberry Pi 5 (16 GB RAM), Ansible, Ray Head, DAG Scheduler & Router |
| **Workers (10×)** | `rp1`–`rp10` | `192.168.1.221`–`230` | Raspberry Pi 5 (8 GB RAM, Cortex-A76 @ 2.4 GHz), Ollama, `pi_telemetry_agent` |


---

## ⚙️ Installation & Cluster Deployment

### 1. Controller Setup (`rp0`)

Python 3.11+ is required on the master node (`rp0`). Install dependencies inside a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scikit-learn networkx matplotlib sentence-transformers ollama openai psutil
```

### 2. Worker Model Provisioning (`rp1`–`rp10`)

Ensure Ollama is running on all 10 Raspberry Pi workers and pull the quantized small LLMs (`Q4_K_M`):

```bash
ansible -i myhosts.yaml nodes -m shell -a \
  "ollama pull qwen2.5:0.5b && ollama pull gemma3:270m && ollama pull qwen2.5:1.5b && ollama pull llama3.2:1b"
```

*(Recommended for 8 GB Raspberry Pi 5 stability)* Configure Ollama on workers to prevent multi-model memory contention and enable rapid unloading:

```bash
ansible -i myhosts.yaml nodes -b -m shell -a \
  "mkdir -p /etc/systemd/system/ollama.service.d && printf '[Service]\nEnvironment=\"OLLAMA_MAX_LOADED_MODELS=1\"\nEnvironment=\"OLLAMA_NUM_PARALLEL=1\"\nEnvironment=\"OLLAMA_KEEP_ALIVE=2m\"\n' > /etc/systemd/system/ollama.service.d/override.conf && systemctl daemon-reload && systemctl restart ollama"
```

### 3. Deploy Hardware Power & Thermal Telemetry Agent

Deploy `pi_telemetry_agent.py` as a `systemd` service across `rp1`–`rp10` to sample real-time Raspberry Pi 5 PMIC power (`vcgencmd pmic_read_adc`), CPU temperature, and RAM utilization on port `9101`:

```bash
chmod +x run_deploy_telemetry.sh
./run_deploy_telemetry.sh
```

Verify that all 10 nodes respond:
```text
192.168.1.221:9101 -> {"power_watts": 3.12, "cpu_percent": 4.2, "mem_used_mb": 1420.5, "mem_percent": 17.8, "temp_c": 48.2}
```

---

## 🚀 Reproducing Experiments

All evaluation scripts support **resume checkpointing** via `.jsonl` logs and output summary CSVs (and figures where applicable).

### 1. State-of-the-Art Comparison (`PipeLLM`, `EdgeLLM`, `ExeGPT`)
```bash
python ollama/model_v2/run_reviewer2_1_sota_exp.py --limit 50 --concurrency 3 --slo 15.0
```

### 2. Multi-Agent & Routing Baseline Comparison
```bash
python ollama/model_v2/run_reviewer1_1_exp.py --limit 50 --tau 15.0
```

### 3. Leave-One-Out Ablation Study
Isolates prompt decomposition, dynamic memory routing, Kahn DAG parallelism, collaborative aggregation, and LLM distillation under concurrent bursts:
```bash
python ollama/model_v2/run_ablation_study.py --limit 50 --concurrency 4
```

### 4. Fault-Tolerance, Reliability & PMIC Energy Stress Tests
Evaluates $R(t)$, MTTR, Joules/query, EDP, ODRR privacy, and Byzantine outlier pruning across 1–3 node crashes, 5%–15% packet loss, and 3.5× heterogeneous throttling:
```bash
python ollama/model_v2/run_reliability_exp.py --limit 30 --tau 7.5 --deadline 45.0
python ollama/model_v2/visualize_reliability_paper.py --csv evaluation/reliability_results/reliability_summary.csv
```

### 5. One-at-a-Time (OAT) Sensitivity & Pareto Trade-Off Analysis
*(Optional: set your OpenAI-compatible Cloud API key in `run_reviewer2_3_exp.py` or via environment variables before running)*:
```bash
python ollama/model_v2/run_reviewer2_3_exp.py --limit 8
```

### 6. Prerequisite-Aware DAG Validation (Algorithm 1)
```bash
# Phase 1: Intrinsic graph validation (fast gate-only check)
python ollama/model_v2/run_reviewer2_4_exp.py --skip_cluster

# Phase 1 + Phase 2: Full end-to-end execution impact on the 10-Pi cluster
python ollama/model_v2/run_reviewer2_4_exp.py --model qwen2.5:0.5b
```

### 7. Cross-Dataset Generalization & Mixed Workload Replay
Evaluates across `HotpotQA`, `GSM8K`, `MMLU`, and `ContextQA` ($PI=\{Q,C,A\}$), plus steady/bursty traffic traces:
```bash
# Built-in multi-domain suite (works offline)
python ollama/model_v2/run_reviewer1_5_exp.py --limit_per_task 5 --workload_size 40 --pattern bursty

# With real HuggingFace benchmarks (`pip install datasets` required)
python ollama/model_v2/run_reviewer1_5_exp.py --use_hf --limit_per_task 25 --workload_size 40 --pattern steady
```

---

## 📄 Citation

If you find this framework or benchmark suite useful in your research, please cite our paper:

```bibtex
@article{edge_llm_collaborative_2026,
  title   = {Collaborative Inference of Small LLMs with Dynamic Request Routing Strategies in Resource-Aware Edge Clusters},
  journal = {GitHub},
  year    = {2026},
  note    = {Under Revision}
}
```

## 📜 License

This project is released under the [MIT License](LICENSE).