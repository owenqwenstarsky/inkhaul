#!/usr/bin/env python3
"""Unit tests for calibrated LongHaul trace replay and RunPod prefill benchmark tools."""

from __future__ import annotations

import http.server
import json
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import longhaul_trace_replay as replay  # noqa: E402
import runpod_prefill_bench as bench  # noqa: E402


class TestLongHaulTraceReplay(unittest.TestCase):
    def _make_qwen38_header(self) -> replay.TraceHeader:
        # 3-group Qwen3.8-Flash-Next UD-Q4_K_XL shape: 43 / 4 / 1 layers, 512 experts, 10 active
        mib = 1024 * 1024
        g0_sizes = [int(0.97 * mib), int(0.97 * mib), int(0.99 * mib)]
        g1_sizes = [int(1.14 * mib), int(1.14 * mib), int(1.14 * mib)]
        g2_sizes = [int(1.27 * mib), int(1.27 * mib), int(1.27 * mib)]
        hb0 = 43 * 512 * sum(g0_sizes)
        hb1 = 4 * 512 * sum(g1_sizes)
        hb2 = 1 * 512 * sum(g2_sizes)
        dev_hb = hb0 + hb1 + hb2
        groups = [
            replay.TraceGroup(0, 512, list(range(3, 46)), 1.0, 1.0, hb0, dev_hb, 256, g0_sizes),
            replay.TraceGroup(0, 512, [0, 1, 46, 47], 1.0, 1.0, hb1, dev_hb, 256, g1_sizes),
            replay.TraceGroup(0, 512, [2], 1.0, 1.0, hb2, dev_hb, 256, g2_sizes),
        ]
        return replay.TraceHeader(n_layer=48, n_expert_used=10, groups=groups)

    def test_streamed_prompt(self) -> None:
        group = replay.TraceGroup(0, 5, [0, 1], 1, 1, 100, 100, 1, [10])
        hdr = replay.TraceHeader(2, 2, [group])
        records = [replay.TraceRecord(il, 2, ids) for ids in ((3, 1), (1, 4), (4, 3)) for il in range(2)]
        base = replay.replay_prompt(hdr, records, [2], 3, 3, False)
        streamed = replay.replay_prompt(hdr, records, [2], 3, 3, True)
        self.assertEqual(base["assignments"], streamed["assignments"])
        self.assertEqual(base["fills"], 12)
        self.assertEqual(streamed, dict(assignments=12, waves=4, fills=6, bytes=60, jobs=6))
        self.assertEqual(replay.replay_prompt(hdr, records, [5], 3, 3, False),
                         replay.replay_prompt(hdr, records, [5], 3, 3, True))
        for bad in (records[:-1], records[::-1], records + records):
            with self.assertRaises(ValueError):
                replay.replay_prompt(hdr, bad, [2], 3, 3, True)

    def test_compute_group_slots_matches_cpp_allocator(self) -> None:
        hdr = self._make_qwen38_header()
        budget_bytes = 21 * 1024 * 1024 * 1024
        slots = replay.compute_group_slots(hdr, budget_bytes)
        self.assertEqual(len(slots), 3)
        # Single-layer group fits 100% (512 experts) at 21 GiB budget
        self.assertEqual(slots[2], 512)
        # Every group has at least one full layer (512 slots) reserved since reserve(52) <= 10.5 GiB
        self.assertGreaterEqual(slots[0], 512)
        self.assertGreaterEqual(slots[1], 512)
        # Total allocated bytes including +1 extra slot and alignment must not exceed budget
        total_alloc = sum(replay.alloc_size(g, s) for g, s in zip(hdr.groups, slots))
        self.assertLessEqual(total_alloc, budget_bytes)

    def test_count_coalesced_jobs_respects_staging_and_adjacency(self) -> None:
        mib = 1024 * 1024
        # 3 tensors of 2 MiB each, 8 MiB staging -> max_run = 4 experts per job
        expert_sizes = [2 * mib, 2 * mib, 2 * mib]
        # 6 consecutive (expert, slot) pairs -> splits into 4 + 2 = 2 jobs per tensor = 6 jobs
        fills_contig = [(e, e) for e in range(6)]
        self.assertEqual(replay.count_coalesced_jobs(fills_contig, expert_sizes, 8 * mib), 6)
        # Disjoint slots -> 6 jobs per tensor = 18 jobs
        fills_frag = [(e, e * 2) for e in range(6)]
        self.assertEqual(replay.count_coalesced_jobs(fills_frag, expert_sizes, 8 * mib), 18)

    def test_whole_layer_retention_beats_ephemeral_on_multi_ubatch_scan(self) -> None:
        # 4 layers, 8 experts/layer, cache holds 2 full layers (16 slots) -> 1 pinned layer + 1 streaming window
        g = replay.TraceGroup(0, 8, [0, 1, 2, 3], 1.0, 1.0, 4 * 8 * 1024, 4 * 8 * 1024, 64, [1024])
        hdr = replay.TraceHeader(n_layer=4, n_expert_used=2, groups=[g])
        # 3 consecutive large prefill ubatches touching all 8 experts in layers 0..3
        records = []
        for _ in range(3):
            for il in range(4):
                # 16 tokens * 2 experts = 32 ids covering all 8 experts (n_tokens = 16 > PREFILL_THOLD)
                ids = tuple((i % 8) for i in range(32))
                records.append(replay.TraceRecord(layer=il, n_used=2, ids=ids))

        st_eph = replay.simulate_policy(hdr, records, [16], policy="ephemeral", staging_bytes=8 * 1024 * 1024)
        st_wl = replay.simulate_policy(hdr, records, [16], policy="whole_layer", staging_bytes=8 * 1024 * 1024)
        # Ephemeral LRU thrashes across all 3 ubatches (0 hits)
        self.assertEqual(st_eph.pre_hits, 0)
        # Whole-layer pins layer 0 across ubatches 2 and 3 (16 hits out of 96)
        self.assertGreater(st_wl.pre_hits, st_eph.pre_hits)
        self.assertLess(st_wl.pre_bytes, st_eph.pre_bytes)


class TestRunpodPrefillBench(unittest.TestCase):
    def test_distinct_prompts_have_unique_prefixes(self) -> None:
        p1 = bench.make_distinct_prompt(128, "run-a")
        p2 = bench.make_distinct_prompt(128, "run-b")
        self.assertNotEqual(p1[:40], p2[:40])

    def test_summarize_result_units_and_fields(self) -> None:
        timings = {
            "cache_n": 0,
            "prompt_n": 2048,
            "prompt_ms": 4000.0,
            "prompt_per_second": 512.0,
            "predicted_n": 32,
            "predicted_per_second": 40.0,
            "moe_cache": {
                "prefill_hit_rate": 0.25,
                "prefill_read_mib": 50000.0,
                "prefill_read_ms": 2500.0,
                "decode_hit_rate": 0.6,
                "decode_read_mib": 100.0,
                "decode_read_ms": 20.0,
            },
        }
        res = bench.summarize_result(4050.0, 4850.0, timings, {}, 10, 80)
        self.assertEqual(res["prefill_mib_s"], 20000.0)
        self.assertEqual(res["non_read_heuristic_ms"], 1500.0)
        self.assertEqual(res["decode_read_ms"], 20.0)

    def test_live_tokenize_and_streaming_chat(self) -> None:
        class FakeHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path == "/tokenize":
                    body = json.dumps({"tokens": [1, 2, 3, 4, 5]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/v1/chat/completions":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    ev1 = {"choices": [{"delta": {"content": "Hello"}}]}
                    ev2 = {
                        "choices": [{"delta": {"content": " world"}}],
                        "timings": {
                            "prompt_n": 64,
                            "prompt_ms": 100.0,
                            "prompt_per_second": 640.0,
                            "predicted_n": 2,
                            "predicted_per_second": 50.0,
                            "moe_cache": {
                                "prefill_hit_rate": 0.5,
                                "prefill_read_mib": 500.0,
                                "prefill_read_ms": 50.0,
                                "decode_hit_rate": 0.8,
                                "decode_read_mib": 10.0,
                                "decode_read_ms": 2.0,
                            },
                        },
                    }
                    self.wfile.write(("data: " + json.dumps(ev1) + "\n\n").encode("utf-8"))
                    self.wfile.write(("data: " + json.dumps(ev2) + "\n\n").encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                else:
                    self.send_response(404)
                    self.end_headers()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{port}"
            headers = {"Content-Type": "application/json"}
            tok = bench.measure_tokenize(url, "hello world", headers, 10.0)
            self.assertEqual(tok["n_tokens"], 5)
            self.assertIn("tokenize_ms", tok)

            res = bench.measure_stream_chat(url, "qwen3.8", [{"role": "user", "content": "hi"}], 8, headers, 10.0)
            self.assertIsNotNone(res["ttft_ms"])
            self.assertEqual(res["prompt_n"], 64)
            self.assertEqual(res["prefill_mib_s"], 10000.0)
            self.assertEqual(res["out_chars"], len("Hello world"))
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
