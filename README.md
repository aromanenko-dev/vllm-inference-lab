# vLLM Inference Lab

A collection of hands-on projects exploring efficient LLM inference with [vLLM](https://github.com/vllm-project/vllm).

Each folder is a self-contained experiment, progressing from basic serving to full fine-tune-to-deploy pipelines.

## Projects

| # | Project | Topics |
|---|---------|--------|
| 01 | [Inference Starter Kit](./01-inference-starter/) | vLLM server, OpenAI-compatible API, PagedAttention, continuous batching |
| 02 | *(coming soon)* Quantization Comparison | LLM Compressor, W8A8 vs W4A16, perplexity, throughput tradeoffs |
| 03 | *(coming soon)* Benchmark Dashboard | GuideLLM, lm-eval, Streamlit visualization |
| 04 | *(coming soon)* Fine-tune → Quantize → Serve | QLoRA, adapter merging, end-to-end pipeline |

## Stack

- [vLLM](https://github.com/vllm-project/vllm) — LLM inference and serving engine
- [LLM Compressor](https://github.com/vllm-project/llm-compressor) — quantization
- [GuideLLM](https://github.com/neuralmagic/guidellm) — throughput/latency benchmarking
- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) — model quality evaluation

## Background

Projects built after completing the [Fast & Efficient LLM Inference with vLLM](https://www.deeplearning.ai/courses/fast-and-efficient-llm-inference-with-vllm) short course (DeepLearning.AI × Red Hat).
