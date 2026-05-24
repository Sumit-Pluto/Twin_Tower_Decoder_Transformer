# 🧬 Genome SLM — Variant Pathogenicity Predictor (from scratch + custom CUDA)

A small Transformer **language model for DNA**, built **from scratch**, that predicts whether a single
point mutation is **pathogenic** (disease-causing) or **benign** (harmless). The multi-head attention is
implemented as a **hand-written CUDA kernel** (custom softmax forward + backward) — not `torch.nn.MultiheadAttention`.

> **Live demo:** https://huggingface.co/spaces/Sumitx369/Genome_SLM
> **Status:** research / educational project — **not** a clinical tool.

---

## Table of contents
- [What it does](#what-it-does)
- [Pathogenic vs. benign](#pathogenic-vs-benign)
- [Why it matters](#why-it-matters)
- [Architecture](#architecture)
- [The "from scratch" CUDA boundary](#the-from-scratch-cuda-boundary)
- [Data pipeline](#data-pipeline)
- [Results](#results)
- [Repository structure](#repository-structure)
- [How to run](#how-to-run)
- [Deployment](#deployment)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Tech stack](#tech-stack)

---

## What it does

Given a **128-base reference DNA window** and an **alternate base** at the center position, the model
outputs the probability that the resulting point mutation is pathogenic vs. benign. It learns the
"grammar" of DNA context around a mutation and scores the change.

## Pathogenic vs. benign

| Term | Meaning |
|------|---------|
| **Pathogenic** | The mutation disrupts gene function and is associated with disease. |
| **Benign** | The mutation is tolerated — normal natural variation, no disease link. |

Clinical genetics also uses a third label, *Variant of Uncertain Significance (VUS)*; this project trains
only on confidently-labeled Pathogenic/Benign variants from ClinVar.

## Why it matters

Sequencing one human genome surfaces **millions of variants**, the overwhelming majority harmless.
Identifying the few that might cause disease is a major bottleneck. Variant-effect models help
**triage** candidates so clinicians and researchers can focus expert review where it counts.

---

## Architecture

A **twin-tower bidirectional encoder**. The same encoder reads the *reference* and *mutated (alt)*
windows; classification happens on their **difference**, because pathogenicity is about what the
mutation *changed*. The encoder is **bidirectional** (not decoder/causal) since a mutation's effect
depends on context on **both** sides.

```
        REF window (128 tokens)              ALT window (128 tokens)
                │                                     │
                ▼                                     ▼
        Token + Positional Embedding   (shared weights, both towers)
                │                                     │
        ╔═══════════════════════╗           ╔═══════════════════════╗
        ║  TRANSFORMER ENCODER  ║           ║  TRANSFORMER ENCODER  ║
        ║  × N layers           ║           ║  × N layers           ║
        ║   LayerNorm           ║           ║   LayerNorm           ║
        ║   Multi-Head Attn  ◄──╫── CUSTOM ─╫──►  Multi-Head Attn   ║  ★ hand-written
        ║   (cuBLAS + custom    ║   CUDA    ║   CUDA softmax kernel ║    CUDA kernel
        ║    softmax kernel)    ║  kernels  ║                       ║
        ║   + residual          ║           ║   + residual          ║
        ║   LayerNorm           ║           ║   LayerNorm           ║
        ║   FFN (GELU)          ║           ║   FFN (GELU)          ║
        ║   + residual          ║           ║   + residual          ║
        ╚═══════════╤═══════════╝           ╚═══════════╤═══════════╝
                    ▼                                   ▼
            mean-pool → h_ref                   mean-pool → h_alt
                    └─────────────┬─────────────────────┘
                                  ▼
                Δ = [ h_alt − h_ref ; h_alt ; h_ref ]   ← "what changed" signal
                                  ▼
                    Classifier MLP → softmax → P(pathogenic), P(benign)
```

**Default config:** `d_model=128`, `n_layers=4`, `n_heads=4`, `window=128`, single-nucleotide tokens
(A/C/G/T/N). ~1M parameters — small enough to train on a Colab T4.

---

## The "from scratch" CUDA boundary

The point of the project is to implement attention **without** prebuilt attention modules. The deliberate
boundary (this is exactly how production kernels are written — nobody hand-rolls GEMM):

| Component | Implementation |
|---|---|
| **Softmax forward + backward** | ★ **hand-written CUDA kernels** (one block per attention row, shared-memory reductions) |
| Multi-head attention assembly | written by us (an `autograd.Function`) — **not** `nn.MultiheadAttention` |
| Matrix multiplies (Q·Kᵀ, P·V, projections) | **cuBLAS** via `torch::matmul` (industry standard) |
| Optimizer (Adam), tokenizer, data, training loop | Python |

**Attention math:**
```
forward:   S = scale · (Q·Kᵀ)      P = softmax(S)      O = P·V
backward:  dV = Pᵀ·dO              dP = dO·Vᵀ
           dS = scale · (P ⊙ (dP − rowsum(dP⊙P)))
           dQ = dS·K               dK = dSᵀ·Q
```

**Correctness gate.** The CUDA kernel is validated against a pure-PyTorch reference: identical inputs,
forward outputs match to FP32 tolerance, and **all three gradients** (`dQ`, `dK`, `dV`) match PyTorch
autograd. Only after the gate passes is the kernel used for training.

---

## Data pipeline

- **Labels:** [ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/) `Pathogenic` / `Benign` SNVs (GRCh38).
- **Sequence context:** reference windows fetched from the **Ensembl REST API** (batched POST), with the
  alternate allele substituted at the center to build the mutated window.
- **Split:** **gene-aware** — test genes are never seen in training. This prevents the model from
  "cheating" by memorizing genes, which would inflate accuracy on a random split. *This is the single
  most important step for a credible result.*
- A synthetic-but-learnable mode (a bidirectional motif rule) is included for instant end-to-end runs.

---

## Results

Evaluated on a **gene-disjoint** ClinVar test set (test genes unseen in training):

| Metric | Value |
|---|---|
| Test base rate (pathogenic) | 0.34 |
| **ROC-AUC** | **0.733** |
| Average precision | 0.622 |
| Accuracy @0.5 | 0.73 |

Confusion matrix @0.5:
```
              pred benign   pred patho
true benign      257            44       (specificity 85%)
true patho        78            77       (recall 50%)
```

**Reading the result honestly:** ROC-AUC 0.73 on a *gene-disjoint* split is real, non-leaky signal for a
~1M-param model trained from scratch (production tools like AlphaMissense reach ~0.9+ but are far larger,
genome-pretrained, and use protein structure). The model is strong at ruling out benign variants but
under-calls pathogenic ones at the 0.5 threshold — addressable with threshold tuning and class weighting.

---

## Repository structure

```
.
├── genome_slm_from_scratch.ipynb   # end-to-end Colab notebook (data → CUDA kernel → train → eval → export)
├── build_notebook.py               # generator script that produces the notebook
├── attention_kernel.cu             # hand-written CUDA softmax fwd/bwd (written by the notebook)
├── app.py                          # Gradio inference demo (Hugging Face Spaces)
├── requirements.txt                # demo dependencies (gradio, onnxruntime, numpy)
├── genome_slm.onnx                 # exported model graph
├── genome_slm.onnx.data            # exported model weights (external)
└── genome_slm.pt                   # trained PyTorch checkpoint (master copy)
```

---

## How to run

**Train (Google Colab, GPU runtime):**
1. Open `genome_slm_from_scratch.ipynb` in Colab → *Runtime → Change runtime type → GPU*.
2. Run top to bottom. The CUDA kernel compiles in-notebook via `torch.utils.cpp_extension`.
3. Watch the **gradient-match validation** (Module 5) pass, then training and held-out evaluation.
4. Set `USE_REAL_DATA = True` for the ClinVar/Ensembl pipeline (default is synthetic for speed).

**Run the demo locally:**
```bash
pip install -r requirements.txt
python app.py
```

---

## Deployment

The trained model is exported to **ONNX** (a custom CUDA `autograd.Function` can't be exported directly,
so weights are loaded into the mathematically-identical pure-PyTorch variant first) and served with
**ONNX Runtime** in a **Gradio** app on **Hugging Face Spaces** — no GPU needed for inference.

---

## Limitations

- Research/educational demo — **not for clinical or diagnostic use**.
- Fixed **128 bp** context window; **single-base substitutions** only (no indels/structural variants).
- Trained on a modest ClinVar subset; performance is bounded by data size and lack of pretraining.
- ClinVar labels carry known biases (well-studied genes over-represented).

## Roadmap

- [ ] Scale training data (15–20k+ variants).
- [ ] Masked-language-model **pretraining** on genomic windows before fine-tuning.
- [ ] Wider context window (512 bp) for splice/regulatory signal.
- [ ] **FlashAttention-style fused CUDA kernel** (tiled softmax×V in shared memory).
- [ ] FP16/BF16 mixed precision (validate in FP32 first).
- [ ] Threshold tuning + class-weighted loss to improve pathogenic recall.

## Tech stack

Python · PyTorch (reference + training harness) · **CUDA / C++** (custom attention kernel via pybind11) ·
cuBLAS · ONNX / ONNX Runtime · Gradio · Hugging Face Spaces · ClinVar · Ensembl REST API.

---

*Built as a portfolio project demonstrating from-scratch Transformer internals, custom CUDA kernel
development with rigorous gradient validation, and an end-to-end ML pipeline applied to genomics.*
