# 🔍 Comparative Analysis of Transformer Models for Semantic Term Retrieval

This project benchmarks small and large transformer architectures for semantic term retrieval using the Multi-Word Term Relatedness (MWTR) dataset.

We evaluate whether larger transformer models truly capture deeper semantic understanding or whether efficient smaller encoders can compete.

---

## Research Questions

- Do larger models improve semantic relatedness understanding?
- How does triplet loss reshape embedding space?
- Can QLoRA fine-tuning make large models feasible on limited hardware?
- Where does the efficiency vs accuracy trade-off lie?

---

## Architecture Overview

### Small Model Pipeline (Bi-Encoders)
- MPNet-base (768d, 109M)
- MiniLM (384d, 33M)
- GTE-small (384d, 33M)

Fine-tuned using Triplet Loss and evaluated for retrieval.

Cross-encoder reranking added to refine precision.

---

### Large Model Pipeline (Cross-Encoders)
- LLaMA-8B
- DeepSeek-7B
- Gemma-7B

Fine-tuned using QLoRA (4-bit quantization + LoRA adapters).

Trained as regression cross-encoders producing semantic similarity scores (0–1).

---

## Evaluation Metricss

- Spearman Correlation
- Pearson Correlation
- Retrieval Precision
- Embedding Similarity Analysis

---
## Key Findings

- GTE-small achieved strongest efficiency-to-performance ratio.
- Large cross-encoders significantly improved fine-grained semantic scoring.
- LLaMA-8B and DeepSeek-7B showed highest correlation with human judgments.
- Large models act as semantic "teacher models" in retrieval systems.

---

## Future Work

- Knowledge distillation from large to small models
- Adaptive routing based on query difficulty
- Real-time interactive retrieval demo

