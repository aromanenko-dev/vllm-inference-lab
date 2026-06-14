# 01 — vLLM Inference Starter Kit

Spin up a local vLLM inference server and explore its OpenAI-compatible API. Covers the core serving concepts: **PagedAttention**, **continuous batching**, and **prefix caching**.

## What's in this project

| File | Purpose |
|------|---------|
| `docker-compose.yml` | Runs a vLLM server exposing port 8000 |
| `.env.example` | Configuration template (model name, GPU settings) |
| `client.py` | Four demos: basic chat, streaming, concurrent requests, metrics |

## Prerequisites

- Docker + Docker Compose
- NVIDIA GPU with ≥ 8 GB VRAM (for Qwen2.5-1.5B)
- A [Hugging Face token](https://huggingface.co/settings/tokens) (free account is enough for open models)

> **No GPU?** Remove the `runtime: nvidia` and `deploy.resources` blocks from `docker-compose.yml`. Inference will be slow but functional for learning purposes.

## Quickstart

```bash
# 1. Clone and enter the project
git clone <your-repo-url>
cd vllm-inference-lab/01-inference-starter

# 2. Set up your environment
cp .env.example .env
# Edit .env: add your HF_TOKEN, adjust MODEL_NAME if needed

# 3. Start the vLLM server
docker compose up

# Wait for: INFO:     Application startup complete.
# First run downloads the model — this takes a few minutes.

# 4. Run the client demos (in another terminal)
pip install openai requests
python client.py           # runs all demos
python client.py --demo streaming
python client.py --demo concurrent
python client.py --demo metrics
```

## Concepts explained

### PagedAttention

Standard LLM serving pre-allocates a contiguous block of GPU memory for each request's KV cache. This wastes memory because you have to allocate for the *maximum* possible sequence length upfront, even if most requests are short.

PagedAttention solves this by managing the KV cache like an OS manages virtual memory — in fixed-size pages allocated on demand. Requests share the same memory pool, pages are reclaimed when requests complete, and there's no fragmentation from over-allocation.

**Why it matters:** more requests fit in GPU memory simultaneously → higher throughput at the same hardware cost.

### Continuous Batching

Older serving systems used *static batching*: wait until you have N requests, process them together, wait for all N to finish before accepting the next batch. This means short requests block waiting for long ones to finish.

Continuous batching (also called in-flight batching) treats each *iteration* of the inference loop as a batching opportunity. As soon as a request finishes generating a token and decides to stop, a new request can join the batch — no waiting. The GPU stays busy.

**Demo 3 (`--demo concurrent`)** shows this in action: N simultaneous requests are served together, so total wall-clock time is much less than N × single-request latency.

### Prefix Caching

When multiple requests share a common prefix (e.g., the same long system prompt, or a RAG context prepended to every query), vLLM can compute the KV cache for that prefix once and reuse it across all requests.

Enabled in `docker-compose.yml` via `--enable-prefix-caching`.

**When it helps most:** chatbots with long system prompts, RAG pipelines where the retrieved context is shared, few-shot prompting with a fixed example block.

## Observing what's happening

```bash
# Watch vLLM server logs (shows batching, memory usage)
docker compose logs -f

# Hit the metrics endpoint directly
curl http://localhost:8000/metrics | grep vllm

# Or use the metrics demo
python client.py --demo metrics
```

Key metrics to watch:

| Metric | What it tells you |
|--------|-------------------|
| `vllm:gpu_cache_usage_perc` | % of KV cache pages in use — high = lots of active requests |
| `vllm:num_requests_running` | Requests currently being processed |
| `vllm:num_requests_waiting` | Requests queued, waiting for memory |
| `vllm:avg_generation_throughput_toks_per_s` | Output tokens per second |

## Changing the model

Edit `MODEL_NAME` in your `.env` file. Some options:

| Model | VRAM needed | Notes |
|-------|-------------|-------|
| `Qwen/Qwen2.5-1.5B-Instruct` | ~4 GB | Good for testing, fast |
| `Qwen/Qwen2.5-3B-Instruct` | ~7 GB | Better quality |
| `Qwen/Qwen2.5-7B-Instruct` | ~16 GB | Solid all-rounder |
| `mistralai/Mistral-7B-Instruct-v0.3` | ~16 GB | Requires HF access approval |

## Next steps

- **[02 — Quantization Comparison](../02-quantization-comparison/):** compress a model with LLM Compressor and measure the accuracy/speed tradeoff
- Try changing `--gpu-memory-utilization` in `docker-compose.yml` and observe how it affects `gpu_cache_usage_perc`
- Replace the Qwen model with a quantized GPTQ/AWQ variant and compare throughput

## References

- [vLLM documentation](https://docs.vllm.ai)
- [PagedAttention paper (Kwon et al., 2023)](https://arxiv.org/abs/2309.06180)
- [vLLM blog: continuous batching](https://blog.vllm.ai/2023/06/20/vllm.html)
- [DeepLearning.AI course: Fast & Efficient LLM Inference with vLLM](https://www.deeplearning.ai/courses/fast-and-efficient-llm-inference-with-vllm)
