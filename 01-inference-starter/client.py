"""
vLLM client examples — 01-inference-starter
Demonstrates the OpenAI-compatible API exposed by vLLM.

Requirements:
    pip install openai requests

Usage:
    # Basic chat completion
    python client.py

    # Run a specific demo
    python client.py --demo streaming
    python client.py --demo concurrent
    python client.py --demo metrics
"""

import argparse
import time
import threading
from openai import OpenAI

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BASE_URL = "http://localhost:8000/v1"
MODEL = "local-model"          # matches --served-model-name in docker-compose.yml
API_KEY = "not-needed"         # vLLM doesn't validate this by default

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)


# ---------------------------------------------------------------------------
# Demo 1 — Basic chat completion
# ---------------------------------------------------------------------------

def demo_basic():
    """Single synchronous request. The simplest possible usage."""
    print("\n=== Demo 1: Basic Chat Completion ===\n")

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant. Be concise."},
            {"role": "user",   "content": "What is the KV cache in LLM inference, in one sentence?"},
        ],
        max_tokens=100,
        temperature=0.7,
    )

    print(f"Response: {response.choices[0].message.content}")
    print(f"\nUsage — prompt tokens: {response.usage.prompt_tokens}, "
          f"completion tokens: {response.usage.completion_tokens}")


# ---------------------------------------------------------------------------
# Demo 2 — Streaming
# ---------------------------------------------------------------------------

def demo_streaming():
    """Stream tokens as they are generated (server-sent events)."""
    print("\n=== Demo 2: Streaming ===\n")

    stream = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": "Explain PagedAttention in 3 bullet points."},
        ],
        max_tokens=200,
        temperature=0.5,
        stream=True,
    )

    print("Streaming response: ", end="", flush=True)
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)
    print()  # newline after stream ends


# ---------------------------------------------------------------------------
# Demo 3 — Concurrent requests (observe continuous batching)
# ---------------------------------------------------------------------------

def _single_request(prompt: str, request_id: int, results: dict):
    """Helper: send one request and record latency."""
    start = time.time()
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=150,
        temperature=0.7,
    )
    elapsed = time.time() - start
    results[request_id] = {
        "latency_s": round(elapsed, 2),
        "tokens": response.usage.completion_tokens,
        "tps": round(response.usage.completion_tokens / elapsed, 1),
    }


def demo_concurrent(n: int = 5):
    """
    Fire N requests simultaneously.
    vLLM's continuous batching means these are served together rather than
    queued sequentially — compare total wall-clock time vs. N × single latency.
    """
    print(f"\n=== Demo 3: {n} Concurrent Requests ===\n")

    prompts = [
        "Name three advantages of quantization in LLM deployment.",
        "What is the difference between TTFT and TPOT?",
        "Explain GPU memory hierarchy in two sentences.",
        "What does GPU memory utilization mean in vLLM?",
        "Why does batch size affect LLM throughput?",
    ][:n]

    results = {}
    threads = [
        threading.Thread(target=_single_request, args=(p, i, results))
        for i, p in enumerate(prompts)
    ]

    wall_start = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall_elapsed = time.time() - wall_start

    print(f"Wall-clock time for {n} concurrent requests: {wall_elapsed:.2f}s\n")
    for i, r in sorted(results.items()):
        print(f"  Request {i}: {r['latency_s']}s | {r['tokens']} tokens | {r['tps']} tok/s")

    total_tokens = sum(r["tokens"] for r in results.values())
    print(f"\n  Aggregate throughput: {round(total_tokens / wall_elapsed, 1)} tok/s")


# ---------------------------------------------------------------------------
# Demo 4 — Server metrics (PagedAttention / KV cache visibility)
# ---------------------------------------------------------------------------

def demo_metrics():
    """
    Fetch Prometheus metrics from vLLM and surface the most useful ones.
    vLLM exposes /metrics — these tell you what's happening inside the engine.
    """
    import requests

    print("\n=== Demo 4: vLLM Server Metrics ===\n")

    try:
        resp = requests.get("http://localhost:8000/metrics", timeout=5)
        resp.raise_for_status()
    except Exception as e:
        print(f"Could not reach /metrics: {e}")
        return

    # Parse the Prometheus text format — just extract the lines we care about
    interesting = [
        "vllm:gpu_cache_usage_perc",
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:num_requests_swapped",
        "vllm:avg_prompt_throughput_toks_per_s",
        "vllm:avg_generation_throughput_toks_per_s",
    ]

    print("Key metrics from vLLM /metrics endpoint:\n")
    for line in resp.text.splitlines():
        if any(line.startswith(key) for key in interesting):
            name, value = line.rsplit(" ", 1)
            print(f"  {name.split('{')[0]:<50} {value}")

    print("\nTip: scrape /metrics with Prometheus + Grafana for a live dashboard.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

DEMOS = {
    "basic":      demo_basic,
    "streaming":  demo_streaming,
    "concurrent": demo_concurrent,
    "metrics":    demo_metrics,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="vLLM client demos")
    parser.add_argument(
        "--demo",
        choices=list(DEMOS.keys()) + ["all"],
        default="all",
        help="Which demo to run (default: all)",
    )
    args = parser.parse_args()

    if args.demo == "all":
        for name, fn in DEMOS.items():
            fn()
    else:
        DEMOS[args.demo]()
