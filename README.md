# Medical Assistant — QLoRA Fine-Tuning of TinyLlama

Fine-tuning TinyLlama-1.1B-Chat to answer medical questions with QLoRA, so that only 0.73% of the parameters train and the whole run fits on a single free-tier T4.

## Setup

| | |
| --- | --- |
| Base model | `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, loaded in 4-bit NF4 (double quantisation, fp16 compute) |
| Data | `lavita/ChatDoctor-HealthCareMagic-100k` — 112,165 instruction/response rows, formatted to ChatML with a fixed system prompt |
| Split | 95/5, then downsampled to 8,000 train / 400 validation |
| LoRA | r=16, alpha=32, dropout 0.05, applied to `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Training | 3 epochs, effective batch 16 (batch 4 × 4 gradient accumulation), lr 2e-4, paged AdamW 8-bit, 100 warmup steps |

## Results

| Metric | Before | After |
| --- | --- | --- |
| Evaluation loss | 2.9449 | 2.0090 |
| Perplexity | 19.01 | 7.46 |

- Trainable parameters: 4,505,600 of 620,111,872 — **0.73%**
- 1,500 optimizer steps, 6,549 seconds on a Tesla T4, final training loss 1.9984

## An honest note on what these numbers mean

Perplexity measures how well the model predicts the next token of held-out text. It does not measure whether the answers are correct, useful or safe, and here the two diverge.

The sample generations stored in the notebook are visibly worse after tuning than before it. Asked about hypertension, the tuned model answers with a bare drug list ("1) Diuretic 2) Antihypertensive 3) Calcium supplement"). Asked about pneumonia, it invents findings and terms — "PNEUMONIA DIAGNOSED BY FLUX REGULATION TEST", "PNEUMOCISSIS".

So the adapter learned the surface distribution of the training data, and it did not become a reliable medical assistant. This is a parameter-efficient fine-tuning exercise on a small slice of one dataset, not a clinical tool, and nothing here was evaluated for factual accuracy or safety.

## Running it

The repository is a single Colab notebook. Open it in Colab with a GPU runtime and run top to bottom; the first cells pip-install `transformers`, `datasets`, `peft`, `accelerate`, `evaluate`, `huggingface_hub`, `bitsandbytes>=0.46.1` and `gradio`. It needs a Hugging Face token to download the base model.

## Status

- The adapter is **not published** to the Hub. The notebook contains a `push_to_hub` call, but `Ziad114/tinyllama-medical-qlora` holds no weights, so the trained adapter exists only in the Colab session that produced it.
- No evaluation beyond perplexity: no accuracy, no F1, no human or LLM-judge scoring.
- The evaluation cell appears twice, so it downloads and re-evaluates on the second run.
- Two `huggingface-cli` cells fail with "command not found" in the current Colab image; the Gradio share link in the output is an expired tunnel.
