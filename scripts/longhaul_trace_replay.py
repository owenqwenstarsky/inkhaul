#!/usr/bin/env python3
"""Offline replay tool for LLAMA_MOE_CACHE_TRACE (MCT1) routing traces.

Measures:
  1. Empirical distinct experts per token for batch sizes B = 1, 2, 4, 8, 16 vs
     independent uniform routing (for speculative n_max and batch economics).
  2. Offline cache hit-rate comparison between standard ClassLRU and
     ephemeral-prefill-tier ClassLRU across configurable cache sizes.
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
from dataclasses import dataclass
from typing import BinaryIO, Dict, List, Sequence, Tuple


@dataclass
class TraceGroup:
    dev_id: int
    n_expert: int
    layers: List[int]
    split: float
    split_sum: float
    host_bytes: int
    dev_host_bytes: int
    alignment: int
    expert_sizes: List[int]

    @property
    def expert_total_bytes(self) -> int:
        return sum(self.expert_sizes)


@dataclass
class TraceHeader:
    n_layer: int
    n_expert_used: int
    groups: List[TraceGroup]


@dataclass
class TraceRecord:
    layer: int
    n_used: int
    ids: Tuple[int, ...]

    @property
    def n_tokens(self) -> int:
        return len(self.ids) // self.n_used if self.n_used > 0 else 0


def read_exact(f: BinaryIO, fmt: str) -> Tuple[object, ...]:
    size = struct.calcsize(fmt)
    data = f.read(size)
    if len(data) != size:
        raise EOFError("unexpected end of trace file")
    return struct.unpack(fmt, data)


def read_trace(path: str) -> Tuple[TraceHeader, List[TraceRecord]]:
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"MCT1":
            raise ValueError(f"unsupported trace magic {magic!r}, expected b'MCT1'")

        n_layer, n_expert_used, n_groups = struct.unpack("<III", f.read(12))
        groups: List[TraceGroup] = []
        for _ in range(n_groups):
            dev_id, n_expert, n_glayers = struct.unpack("<III", f.read(12))
            layers = list(struct.unpack(f"<{n_glayers}I", f.read(4 * n_glayers)))
            split, split_sum, g_host_bytes, d_host_bytes, alignment, n_ref = struct.unpack(
                "<ddQQQI", f.read(44)
            )
            expert_sizes = list(struct.unpack(f"<{n_ref}Q", f.read(8 * n_ref)))
            groups.append(
                TraceGroup(
                    dev_id=dev_id,
                    n_expert=n_expert,
                    layers=layers,
                    split=split,
                    split_sum=split_sum,
                    host_bytes=g_host_bytes,
                    dev_host_bytes=d_host_bytes,
                    alignment=alignment,
                    expert_sizes=expert_sizes,
                )
            )

        records: List[TraceRecord] = []
        while True:
            hdr = f.read(12)
            if not hdr:
                break
            if len(hdr) != 12:
                break
            il, n_used, n_ids = struct.unpack("<iii", hdr)
            raw_ids = f.read(4 * n_ids)
            if len(raw_ids) != 4 * n_ids:
                break
            ids = struct.unpack(f"<{n_ids}i", raw_ids)
            records.append(TraceRecord(layer=il, n_used=n_used, ids=ids))

    return TraceHeader(n_layer=n_layer, n_expert_used=n_expert_used, groups=groups), records


class ClassLRUSim:
    """Python mirror of llama_moe_cache_lru with optional ephemeral prefill tier."""

    N_CLASS = 8
    EPHEMERAL_LIST = 8
    HALF_LIFE = 128.0
    PREFILL_THOLD = 8

    def __init__(self, n_layer: int, n_expert: int, n_slots: int, ephemeral_prefill: bool) -> None:
        self.n_expert = n_expert
        self.n_slots = n_slots
        self.ephemeral_prefill = ephemeral_prefill
        self.slot_of: Dict[Tuple[int, int], int] = {}
        self.key_of: List[Tuple[int, int] | None] = [None] * n_slots
        self.list_of: List[int] = [0] * n_slots
        self.order: List[List[int]] = [[] for _ in range(self.N_CLASS + 1)]
        self.order[0] = list(range(n_slots))
        self.crf: Dict[Tuple[int, int], float] = {}
        self.last_use: Dict[Tuple[int, int], int] = {}
        self.clock: List[int] = [0] * n_layer

    def _move(self, slot: int, dst: int) -> None:
        src = self.list_of[slot]
        self.order[src].remove(slot)
        self.order[dst].append(slot)
        self.list_of[slot] = dst

    def _class_of(self, key: Tuple[int, int]) -> int:
        return min(self.N_CLASS - 1, int(math.log2(self.crf[key])))

    def _use(self, il: int, key: Tuple[int, int]) -> None:
        prev_crf = self.crf.get(key, 0.0)
        prev_t = self.last_use.get(key, -1)
        decayed = prev_crf * math.pow(2.0, -(self.clock[il] - prev_t) / self.HALF_LIFE) if prev_t >= 0 else 0.0
        self.crf[key] = decayed + 1.0
        self.last_use[key] = self.clock[il]

    def _victim(self, il: int, selected: set[int]) -> int:
        if self.order[0] and self.key_of[self.order[0][0]] is None:
            return self.order[0][0]
        if self.ephemeral_prefill:
            for s in self.order[self.EPHEMERAL_LIST]:
                k = self.key_of[s]
                if k is None or k[0] != il or k[1] not in selected:
                    return s
        best_slot = -1
        best_score = -1.0
        for c in range(self.N_CLASS):
            cand = -1
            for s in self.order[c]:
                k = self.key_of[s]
                if k is None or k[0] != il or k[1] not in selected:
                    cand = s
                    break
            if cand < 0:
                continue
            k = self.key_of[cand]
            if k is None:
                return cand
            age = self.clock[k[0]] - self.last_use[k]
            score = math.ldexp(float(age), -c)
            if score > best_score:
                best_score = score
                best_slot = cand
        assert best_slot >= 0
        return best_slot

    def step(self, il: int, ids: Sequence[int], n_tokens: int) -> Tuple[int, int]:
        uniq = list(dict.fromkeys(ids))
        selected = set(uniq)
        if len(uniq) > self.n_slots:
            return 0, len(uniq)

        is_prefill = self.ephemeral_prefill and n_tokens > self.PREFILL_THOLD
        hits = 0
        misses: List[int] = []
        if not is_prefill:
            for e in uniq:
                key = (il, e)
                self._use(il, key)
                s = self.slot_of.get(key)
                if s is not None:
                    self._move(s, self._class_of(key))
                    hits += 1
                else:
                    misses.append(e)
        else:
            for e in uniq:
                key = (il, e)
                s = self.slot_of.get(key)
                if s is not None:
                    if self.list_of[s] == self.EPHEMERAL_LIST:
                        self._move(s, self.EPHEMERAL_LIST)
                    hits += 1
                else:
                    misses.append(e)

        misses.sort()
        for e in misses:
            s = self._victim(il, selected)
            old_key = self.key_of[s]
            if old_key is not None:
                del self.slot_of[old_key]
            key = (il, e)
            self.key_of[s] = key
            self.slot_of[key] = s
            self._move(s, self.EPHEMERAL_LIST if is_prefill else self._class_of(key))

        if not is_prefill:
            self.clock[il] += n_tokens
        return hits, len(misses)


def report_batch_curve(hdr: TraceHeader, records: List[TraceRecord], batch_sizes: List[int]) -> None:
    decode_by_layer: Dict[int, List[Tuple[int, ...]]] = {}
    for rec in records:
        if rec.n_tokens == 1:
            decode_by_layer.setdefault(rec.layer, []).append(rec.ids)

    n_expert = hdr.groups[0].n_expert if hdr.groups else 0
    k = hdr.n_expert_used
    print(f"Batch amortization curve (decode steps, n_expert={n_expert}, top_k={k}):")  # noqa: NP100
    print(f"{'B':>4}  {'Empirical/layer':>16}  {'Empirical/tok':>14}  {'Uniform/tok':>12}  {'Reuse gain':>10}")  # noqa: NP100
    for b in batch_sizes:
        total_distinct = 0
        total_groups = 0
        for steps in decode_by_layer.values():
            n_chunks = len(steps) // b
            for i in range(n_chunks):
                merged: set[int] = set()
                for j in range(b):
                    merged.update(steps[i * b + j])
                total_distinct += len(merged)
                total_groups += 1
        if total_groups == 0:
            continue
        emp_layer = total_distinct / total_groups
        emp_tok = emp_layer / b
        unif_tok = (n_expert * (1.0 - math.pow(1.0 - k / n_expert, b)) / b) if n_expert > 0 else 0.0
        gain = (k / emp_tok) if emp_tok > 0 else 1.0
        print(f"{b:4d}  {emp_layer:16.2f}  {emp_tok:14.2f}  {unif_tok:12.2f}  {gain:9.2f}x")  # noqa: NP100


def report_cache_sim(hdr: TraceHeader, records: List[TraceRecord], budget_mib: int) -> None:
    budget_bytes = budget_mib * 1024 * 1024
    layer_to_group: Dict[int, int] = {}
    for ig, g in enumerate(hdr.groups):
        for il in g.layers:
            layer_to_group[il] = ig

    total_host = sum(g.host_bytes for g in hdr.groups) or 1
    group_slots: List[int] = []
    for g in hdr.groups:
        g_budget = int(budget_bytes * (g.host_bytes / total_host))
        slots = max(1, g_budget // max(1, g.expert_total_bytes))
        group_slots.append(min(slots, len(g.layers) * g.n_expert))

    for label, ephemeral in [("standard ClassLRU", False), ("ephemeral prefill", True)]:
        sims = [
            ClassLRUSim(hdr.n_layer, g.n_expert, group_slots[ig], ephemeral)
            for ig, g in enumerate(hdr.groups)
        ]
        dec_hits = dec_misses = pre_hits = pre_misses = 0
        dec_bytes = pre_bytes = 0
        for rec in records:
            ig = layer_to_group.get(rec.layer)
            if ig is None:
                continue
            h, m = sims[ig].step(rec.layer, rec.ids, rec.n_tokens)
            ebytes = hdr.groups[ig].expert_total_bytes
            if rec.n_tokens <= ClassLRUSim.PREFILL_THOLD:
                dec_hits += h
                dec_misses += m
                dec_bytes += m * ebytes
            else:
                pre_hits += h
                pre_misses += m
                pre_bytes += m * ebytes
        dec_rate = 100.0 * dec_hits / max(1, dec_hits + dec_misses)
        pre_rate = 100.0 * pre_hits / max(1, pre_hits + pre_misses)
        print(  # noqa: NP100
            f"  [{budget_mib:5d} MiB | {label:17s}] "
            f"decode hit={dec_rate:6.2f}% ({dec_bytes / (1024 * 1024):8.1f} MiB) | "
            f"prefill hit={pre_rate:6.2f}% ({pre_bytes / (1024 * 1024):8.1f} MiB)"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay LLAMA_MOE_CACHE_TRACE (MCT1) files offline.")
    parser.add_argument("trace", help="Path to MCT1 trace file")
    parser.add_argument(
        "--sizes-mib",
        type=int,
        nargs="+",
        default=[512, 1024, 2048],
        help="Cache budgets in MiB to simulate (default: 512 1024 2048)",
    )
    parser.add_argument(
        "--batches",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16],
        help="Batch sizes for decode amortization curve (default: 1 2 4 8 16)",
    )
    args = parser.parse_args()

    hdr, records = read_trace(args.trace)
    print(  # noqa: NP100
        f"Loaded trace: layers={hdr.n_layer}, n_expert_used={hdr.n_expert_used}, "
        f"groups={len(hdr.groups)}, records={len(records)}"
    )
    report_batch_curve(hdr, records, args.batches)
    print("\nCache policy comparison:")  # noqa: NP100
    for mib in args.sizes_mib:
        report_cache_sim(hdr, records, mib)
    return 0


if __name__ == "__main__":
    sys.exit(main())
