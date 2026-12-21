# Contributing / Reproducing

This repo contains three AI/ML assignment tasks:

| Folder | Task | Where it runs |
|---|---|---|
| `task1_lora/` | LoRA / QLoRA fine-tune of Qwen2.5-0.5B-Instruct on Banking77 | Colab or Kaggle T4 |
| `task2_rag/` | QA over the Llama 2 paper with embeddings + FAISS | Colab or Kaggle T4 |
| `task3_local_inference/` | Qwen2.5-1.5B fp16 vs 4-bit (Q4_K_M) with Ollama | Colab T4 / Mac |

## Setup

```bash
pip install -r requirements.txt
```

GPU tasks expect a T4-class GPU (Colab/Kaggle). `bitsandbytes` and 4-bit paths will not run on CPU-only machines.

## Reproducing results

- Raw outputs from the submitted run are in each task's `outputs/` or `results/` folder; compare against those before claiming a regression or improvement.
- Record hardware, library versions, and seed/config changes in your PR or notes — small version changes move the numbers.
- Do not commit model weights, checkpoints, or datasets; link to the source instead.

## Changes

- Keep each task self-contained in its folder; shared dependency changes go in the root `requirements.txt`.
- Document any change to prompts, chunking, or quantisation settings, since these drive the reported metrics (Task 1 accuracy, Task 2 recall@5, Task 3 tok/s and memory).
