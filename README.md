# Can Confidence Signals Decide When to Retrieve? A Controlled Study of RAG for Fine-Tuned Small Language Models

Anonymized code, notebooks, and blinded human-evaluation sheets for ACL Rolling Review (ARR).

## Repository Contents

### 1. Training & Evaluation Notebooks (Kaggle)
- `RUN1_llama8b.ipynb` — QLoRA fine-tuning & 4-benchmark evaluation for LLaMA-3.1-8B-Instruct (SciQ, OpenBookQA, ARC-Easy, ARC-Challenge).
- `RUN2_qwen1p5b.ipynb` — QLoRA fine-tuning, 2x2 pipeline-bug ablation (`legacy`, `eot_only`, `prompt_only`, `fixed`), and 4-benchmark evaluation for Qwen2.5-1.5B-Instruct.
- `RUN3_qwen7b.ipynb` — QLoRA fine-tuning & 4-benchmark evaluation for Qwen2.5-7B-Instruct.
- `RUN_extra_seeds.ipynb` — Three-seed stability replication (seeds 42, 123, 2024) on Qwen2.5-1.5B SciQ.
- `RUN_bonus_bge_and_base.ipynb` — Two-way predictive validation of Eq. (1): unfinetuned Base Instruct controls (MPNet) and modern dense retriever controls (`BAAI/bge-large-en-v1.5`) across all three models on SciQ.

### 2. Analysis & Human Evaluation Scripts
- `analyze_study.py` — Deterministic 10,000-bootstrap statistical analysis, hit/miss break-even decomposition ($h^*$), pre-RAG gating (30 held-out 50/50 splits), and confident context derailment / asymmetric override margin evaluation.
  ```bash
  python analyze_study.py results --out results_summary
  ```
- `human_eval_tool.py` — Blinded two-rater sampling (`sample`) and unblinding + Cohen's $\kappa$ scoring (`score`).
  ```bash
  python human_eval_tool.py score human_eval/key.json human_eval/rater1_completed.csv human_eval/rater2_completed.csv
  ```

### 3. Blinded Two-Rater Human Evaluation (`human_eval/`)
- `human_eval/rater1_completed.csv` — Independent blinded annotations by Rater 1 ($N=120$ LLaMA-3.1-8B SciQ pairs).
- `human_eval/rater2_completed.csv` — Independent blinded annotations by Rater 2 ($N=120$ LLaMA-3.1-8B SciQ pairs).
- `human_eval/key.json` — Randomization key mapping blinded A/B columns to Closed-Book vs. RRF.
- `human_eval/human_eval_report.txt` — Full unblinded summary (92.5% correctness agreement, $\kappa=0.762$; 87.9% hallucination agreement, $\kappa=0.527$; 45.8% human-verified derailment on misses).
