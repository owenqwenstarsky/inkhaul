#!/usr/bin/env python3
"""Phase 0 / Phase 1 RunPod & localhost prefill benchmark harness.

Measures independently:
  1. Direct /tokenize latency (separating BPE tokenization from prompt eval).
  2. Streaming SSE TTFT (first meaningful content/reasoning token) with distinct
     prompt prefixes so prompt-cache reuse does not skew cold-prefill timings.
  3. Server `timings` and LongHaul `moe_cache` metrics (`prefill_read_mib`,
     `prefill_read_ms`, `prefill_mib_s = prefill_read_mib / prefill_read_ms * 1000`,
     `decode_read_ms`, `prefill_hit_rate`, `decode_hit_rate`, and heuristic
     `prompt_ms - prefill_read_ms`).

Uses Python standard library only so it runs directly inside any container or laptop.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple


# Deterministic prose pool for constructing prompts of target token counts
_WORDS = (
    "distributed", "inference", "kernel", "memory", "bandwidth", "latency",
    "throughput", "scheduler", "expert", "routing", "attention", "cache",
    "quantized", "tensor", "matrix", "stream", "pipeline", "checkpoint",
    "vector", "context", "gradient", "residual", "storage", "compute",
    "network", "batch", "worker", "telemetry", "measurement", "profile",
)


def make_distinct_prompt(target_tokens: int, run_tag: str) -> str:
    """Build a prompt with a unique leading prefix so prompt cache cannot match across runs."""
    header = f"[bench-run {run_tag}] Summarize the core system theme in one short sentence.\n\n"
    # Empirically ~1.25 tokens per word with punctuation/spaces; adjust slightly on the safe side
    n_words = max(16, int(target_tokens * 0.88))
    body_parts: List[str] = []
    seed = hash(run_tag) & 0xFFFFFFFF
    wlen = len(_WORDS)
    for i in range(n_words):
        w = _WORDS[(i * 7 + seed + (i // 13)) % wlen]
        if i > 0 and i % 16 == 0:
            body_parts.append(f". {w}")
        else:
            body_parts.append(f" {w}")
    return header + "".join(body_parts).strip() + ".\n\nOne-sentence summary:"


def _http_json(url: str, payload: Optional[Dict[str, Any]], headers: Dict[str, str], timeout: float) -> Tuple[Dict[str, Any], float]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return json.loads(raw.decode("utf-8")), dt_ms


def measure_tokenize(base_url: str, text: str, headers: Dict[str, str], timeout: float) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/tokenize"
    try:
        res, dt_ms = _http_json(url, {"content": text, "add_special": True}, headers, timeout)
        tokens = res.get("tokens", [])
        return {"tokenize_ms": round(dt_ms, 2), "n_tokens": len(tokens)}
    except (urllib.error.URLError, urllib.error.HTTPError, KeyError, json.JSONDecodeError) as exc:
        return {"tokenize_error": str(exc)}


def _extract_delta_text(chunk: Dict[str, Any]) -> str:
    choices = chunk.get("choices") or []
    if not choices:
        return ""
    delta = choices[0].get("delta") or {}
    return (delta.get("content") or "") + (delta.get("reasoning_content") or "")


def measure_stream_chat(
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
    headers: Dict[str, str],
    timeout: float,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "timings_per_token": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req_headers = {**headers, "Accept": "text/event-stream"}
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")

    t0 = time.perf_counter()
    ttft_ms: Optional[float] = None
    last_timings: Dict[str, Any] = {}
    last_usage: Dict[str, Any] = {}
    chunks_seen = 0
    out_chars = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            chunks_seen += 1
            text = _extract_delta_text(obj)
            if text:
                out_chars += len(text)
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
            if isinstance(obj.get("timings"), dict):
                last_timings = obj["timings"]
            if isinstance(obj.get("usage"), dict):
                last_usage = obj["usage"]

    total_ms = (time.perf_counter() - t0) * 1000.0
    return summarize_result(ttft_ms, total_ms, last_timings, last_usage, chunks_seen, out_chars)


def summarize_result(
    ttft_ms: Optional[float],
    total_ms: float,
    timings: Dict[str, Any],
    usage: Dict[str, Any],
    chunks_seen: int,
    out_chars: int,
) -> Dict[str, Any]:
    moe_raw = timings.get("moe_cache")
    moe: Dict[str, Any] = moe_raw if isinstance(moe_raw, dict) else {}
    prompt_ms = float(timings.get("prompt_ms", 0.0) or 0.0)
    pre_mib = float(moe.get("prefill_read_mib", 0.0) or 0.0)
    pre_ms = float(moe.get("prefill_read_ms", 0.0) or 0.0)
    pre_mib_s = (pre_mib / pre_ms * 1000.0) if pre_ms > 0.0 else 0.0

    return {
        "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
        "total_ms": round(total_ms, 2),
        "cache_n": int(timings.get("cache_n", 0) or 0),
        "prompt_n": int(timings.get("prompt_n", usage.get("prompt_tokens", 0)) or 0),
        "prompt_ms": round(prompt_ms, 2),
        "prompt_tps": round(float(timings.get("prompt_per_second", 0.0) or 0.0), 2),
        "predicted_n": int(timings.get("predicted_n", usage.get("completion_tokens", 0)) or 0),
        "predicted_tps": round(float(timings.get("predicted_per_second", 0.0) or 0.0), 2),
        "prefill_hit_rate": round(float(moe.get("prefill_hit_rate", 0.0) or 0.0), 4),
        "prefill_read_mib": round(pre_mib, 1),
        "prefill_read_ms": round(pre_ms, 2),
        "prefill_mib_s": round(pre_mib_s, 1),
        "decode_hit_rate": round(float(moe.get("decode_hit_rate", 0.0) or 0.0), 4),
        "decode_read_mib": round(float(moe.get("decode_read_mib", 0.0) or 0.0), 1),
        "decode_read_ms": round(float(moe.get("decode_read_ms", 0.0) or 0.0), 2),
        "non_read_heuristic_ms": round(prompt_ms - pre_ms, 2) if prompt_ms > 0 else None,
        "chunks_seen": chunks_seen,
        "out_chars": out_chars,
    }


def print_table(rows: List[Dict[str, Any]]) -> None:
    hdr = (
        f"{'target':>7} {'prompt_n':>8} {'tok_ms':>7} {'ttft_ms':>9} {'prompt_ms':>10} "
        f"{'pp_tps':>8} {'tg_tps':>7} {'pre_hit':>8} {'pre_MiB':>9} {'pre_ms':>9} "
        f"{'MiB/s':>8} {'dec_rd_ms':>10} {'heur_ms':>9}"
    )
    print(hdr)  # noqa: NP100
    print("-" * len(hdr))  # noqa: NP100
    for r in rows:
        tok_ms = r.get("tokenize_ms")
        ttft = r.get("ttft_ms")
        heur = r.get("non_read_heuristic_ms")
        print(  # noqa: NP100
            f"{str(r.get('target', '')):>7} "
            f"{r.get('prompt_n', 0):8d} "
            f"{(f'{tok_ms:.1f}' if tok_ms is not None else '-'):>7} "
            f"{(f'{ttft:.1f}' if ttft is not None else '-'):>9} "
            f"{r.get('prompt_ms', 0.0):10.1f} "
            f"{r.get('prompt_tps', 0.0):8.1f} "
            f"{r.get('predicted_tps', 0.0):7.1f} "
            f"{100.0 * r.get('prefill_hit_rate', 0.0):7.1f}% "
            f"{r.get('prefill_read_mib', 0.0):9.1f} "
            f"{r.get('prefill_read_ms', 0.0):9.1f} "
            f"{r.get('prefill_mib_s', 0.0):8.1f} "
            f"{r.get('decode_read_ms', 0.0):10.1f} "
            f"{(f'{heur:.1f}' if heur is not None else '-'):>9}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure tokenization, streaming TTFT, and LongHaul prefill metrics.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of llama-server (default: http://127.0.0.1:8000)")
    parser.add_argument("--model", default="qwen3.8-flash-next", help="Model alias for /v1/chat/completions")
    parser.add_argument("--api-key", default=os.environ.get("LLAMA_API_KEY", ""), help="Optional Bearer token")
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 2048, 8192], help="Target prompt token lengths")
    parser.add_argument("--repeats", type=int, default=1, help="Repeats per prompt length (each uses a distinct prefix)")
    parser.add_argument("--max-tokens", type=int, default=32, help="Completion tokens per request (default: 32)")
    parser.add_argument("--timeout", type=float, default=600.0, help="Per-request HTTP timeout in seconds")
    parser.add_argument("--skip-tokenize", action="store_true", help="Skip separate /tokenize latency probe")
    parser.add_argument("--json-out", default="", help="Optional path to write full JSON results")
    args = parser.parse_args()

    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    all_rows: List[Dict[str, Any]] = []
    for length in args.lengths:
        run_ttfts: List[float] = []
        for rep in range(args.repeats):
            tag = f"len{length}-r{rep}-{uuid.uuid4().hex[:8]}"
            prompt = make_distinct_prompt(length, tag)
            tok_info = {} if args.skip_tokenize else measure_tokenize(args.url, prompt, headers, args.timeout)
            res = measure_stream_chat(
                args.url,
                args.model,
                [{"role": "user", "content": prompt}],
                args.max_tokens,
                headers,
                args.timeout,
            )
            row = {"target": length, "repeat": rep, "tag": tag, **tok_info, **res}
            all_rows.append(row)
            if res["ttft_ms"] is not None:
                run_ttfts.append(res["ttft_ms"])
        if len(run_ttfts) >= 2:
            print(  # noqa: NP100
                f"[len={length}] median TTFT={statistics.median(run_ttfts):.1f} ms, "
                f"max TTFT={max(run_ttfts):.1f} ms (n={len(run_ttfts)})"
            )

    print_table(all_rows)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"url": args.url, "model": args.model, "rows": all_rows}, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
