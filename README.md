# Evidence-Knowledge Competition in Language Models

Code for reproducing the experiments in
**"Knowing Without Saying: How Contextual Evidence Survives but Fails to Surface in Transformers"**.

## Overview

This codebase implements the **Evidence-Knowledge Competition (EKC)** framework
for analyzing how language models balance parametric knowledge against contextual
evidence across layers. The key experiments are:

| Experiment | Script | Description |
|---|---|---|
| **EKC Trajectories** | `ekc_trajectory_analysis.py` | Layer-wise E, K, R curves and group classification |
| **Logit Lens & Linear Margin Lens** | `ekc_tuned_lens.py` | Naive logit lens, translation probe, and Ridge-regression margin probe |
| **Causal Intervention** | `ekc_trajectory_intervention.py` | Directional residual-stream suppression at the evidence peak |
| **Bridging & Dose-Response** | `ekc_bridging_dose.py` | cos(V, D) alignment and λ-sweep across D/V/V+D axes |
| **Evidence Direction** | `ekc_evidence_direction.py` | Causal evidence direction via s⁻ vs s⁰ contrast |

## Setup

```bash
pip install -r requirements.txt
```

Models used (downloaded automatically via HuggingFace):
- `Qwen/Qwen2.5-7B-Instruct`
- `meta-llama/Llama-3.1-8B-Instruct`
- `mistralai/Mistral-7B-Instruct-v0.3`

Datasets (downloaded automatically):
- HotpotQA (`hotpot_qa/distractor`)
- 2WikiMultihopQA (`framolfese/2WikiMultihopQA`)
- MuSiQue (`bdsaglam/musique`)
- CounterFact (`counterfact`)
- Knowledge Conflict / ConflictQA (`knowledge_conflict`, default file:
  `conflictQA-popQA-qwen7b.json`)

## Reproducing Results

### Step 0: Tri-Support Construction + EKC Matrix

```bash
# Constructs s+/s-/s0 prompts, retention baselines, EKC signals, trajectories
cd src
bash ../sh/run_pipeline.sh 0 1 2   # GPU IDs for qwen/llama/mistral
```

### CounterFact + Knowledge Conflict Full SSC

```bash
# Full reproduction on the two knowledge-conflict datasets.
bash sh/run_counterfact_knowledge_conflict_ssc.sh 0 1 2

# Common fast smoke run:
MODELS="qwen" DATASETS="counterfact" N_PAIRS=50 N_PAIRS_LAYER=30 N_PAIRS_EKC=30 \
STAGES="tri layer ekc traj" bash sh/run_counterfact_knowledge_conflict_ssc.sh 0

# Optional local data overrides:
export SSC_COUNTERFACT_PATH=/path/to/counterfact.json
export SSC_CONFLICTQA_FILE=conflictQA-popQA-qwen7b.json
```

### Step 1: Logit Lens + Linear Margin Lens

```bash
# Per-layer naive logit lens, translation probe, and Ridge margin probe
bash ../sh/run_tuned_lens.sh 0 1 2
```

### Step 2: Causal Intervention

```bash
# Directional suppression at the evidence peak
bash ../sh/run_intervention.sh 0 1 2
```

### Step 3: Bridging + Dose-Response

```bash
# cos(V,D) alignment and λ-sweep (D/V/V+D axes)
bash ../sh/run_bridging_dose.sh 0 1 2
```

### Step 4: Evidence Direction (Causal)

```bash
# V_l^ev = mean(h^{s-} - h^{s0}) and dose-response with causal axis
bash ../sh/run_evidence_direction.sh 0 1 2
```
