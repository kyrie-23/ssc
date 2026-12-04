
# Knowing Without Saying: Evidence-Knowledge Competition in LLMs

Official implementation of **"Knowing Without Saying: How Contextual Evidence Survives but Fails to Surface in Transformers"** (NeurIPS 2026).

## Overview

This repository implements the **Evidence-Knowledge Competition (EKC)** framework to investigate how language models handle conflicts between parametric knowledge and contextual evidence.

### Key Findings

- **Late-Layer Reversal:** Context-supported answers can gain support in intermediate layers but are overridden in the final ~40% of the network.
- **Dual-Track Computation:** Linearly readable answer information (V) and output preference (D) follow nearly orthogonal directions.
- **Causal Intervention:** Suppressing prior-restoring residual updates along D recovers the evidence-over-prior preference in **96.9%** of collapse cases, with **46.4%** behavioral rescue.

### Main Experiments

| Experiment | Script | Description |
|---|---|---|
| EKC Trajectories | `ekc_trajectory_analysis.py` | Layer-wise evidence, knowledge, and residual signals |
| Logit & Margin Lens | `ekc_tuned_lens.py` | Naive lens, translation probe, and Ridge margin probe |
| Causal Intervention | `ekc_trajectory_intervention.py` | Targeted residual-stream suppression |
| Bridging & Dose-Response | `ekc_bridging_dose.py` | V/D alignment and intervention strength sweeps |
| Evidence Direction | `ekc_evidence_direction.py` | Evidence-induced activation differences |

## Setup

```bash
pip install -r requirements.txt
```

**Models:** Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, Qwen2.5-7B-Instruct.

**Datasets:** HotpotQA, 2WikiMultiHopQA, MuSiQue, CounterFact, and ConflictQA.

Models and datasets are downloaded automatically through Hugging Face unless local paths are specified.

## Reproducing Experiments

The following commands assume execution from the repository root. GPU IDs `0 1 2` correspond to Qwen, Llama, and Mistral.

### Step 0: Data Construction & EKC Analysis

Construct paired contexts (s+, s-, s0) and compute layer-wise EKC signals.

```bash
(cd src && bash ../sh/run_pipeline.sh 0 1 2)
```

### Step 1: Logit Lens & Linear Margin Lens

```bash
bash sh/run_tuned_lens.sh 0 1 2
```

### Step 2: Causal Intervention

```bash
bash sh/run_intervention.sh 0 1 2
```

### Step 3: V/D Geometry & Dose-Response

```bash
bash sh/run_bridging_dose.sh 0 1 2
```

### Step 4: Evidence Direction

```bash
bash sh/run_evidence_direction.sh 0 1 2
```

### Additional Benchmarks: CounterFact & ConflictQA

Run the full pipeline:

```bash
bash sh/run_counterfact_knowledge_conflict_ssc.sh 0 1 2
```

For a quick smoke test:

```bash
MODELS="qwen" DATASETS="counterfact" \
N_PAIRS=50 N_PAIRS_LAYER=30 N_PAIRS_EKC=30 \
STAGES="tri layer ekc traj" \
bash sh/run_counterfact_knowledge_conflict_ssc.sh 0
```

Optional local dataset overrides:

```bash
export SSC_COUNTERFACT_PATH=/path/to/counterfact.json
export SSC_CONFLICTQA_FILE=conflictQA-popQA-qwen7b.json
```

## Citation

If you find this work useful, please cite:

```
@misc{jin2026knowingsayingcontextualevidence,
      title={Knowing Without Saying: How Contextual Evidence Survives but Fails to Surface in Transformers}, 
      author={Ruochen Jin and Tianyu Pang and Chenxi Lin and Lei Hsiung and Jun Jie Ou Yang and Tao Wen and Yujun Yan and Yaoqing Yang},
      year={2026},
      eprint={2612.00761},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.00761}, 
}
```
