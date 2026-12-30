#!/usr/bin/env python3
"""Offline replay tool for LLAMA_MOE_CACHE_TRACE (MCT1) routing traces.

Measures:
  1. Empirical distinct experts per token for batch sizes B = 1, 2, 4, 8, 16 vs
     independent uniform routing (for speculative n_max and batch economics).
  2. Calibrated offline cache simulation matching llama-moe-cache.cpp group
     allocation, coalesced transfer job modeling (source/dest adjacency and
     per-tensor staging limits), and policy comparison:
       - standard ClassLRU
       - ephemeral prefill tier ClassLRU
       - whole-layer retention (scan-resistant prefill tier)
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
from dataclasses import dataclass
from typing import Any, BinaryIO, Dict, List, Sequence, Tuple

STAGING_MIN_BYTES = 8 * 1024 * 1024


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


@dataclass
class SimStats:
    dec_hits: int = 0
    dec_misses: int = 0
    dec_bytes: int = 0
    dec_jobs: int = 0
    pre_hits: int = 0
    pre_misses: int = 0
    pre_bytes: int = 0
    pre_jobs: int = 0


def read_exact(f: BinaryIO, fmt: str) -> Tuple[Any, ...]:
    size = struct.calcsize(fmt)
    data = f.read(size)
    if len(data) != size:
        raise EOFError("unexpected end of trace file")
    return struct.unpack(fmt, data)


def read_trace(path: str, strict: bool = False) -> Tuple[TraceHeader, List[TraceRecord]]:
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"MCT1":
            raise ValueError(f"unsupported trace magic {magic!r}, expected b'MCT1'")

        n_layer, n_expert_used, n_groups = read_exact(f, "<III")
        groups: List[TraceGroup] = []
        for _ in range(n_groups):
            dev_id, n_expert, n_layers_g = read_exact(f, "<III")
            layers = list(read_exact(f, f"<{n_layers_g}I"))
            split, split_sum, host_bytes, dev_host_bytes, alignment, n_tensors = read_exact(
                f, "<ddQQQI"
            )
            expert_sizes = list(read_exact(f, f"<{n_tensors}Q"))
            groups.append(
                TraceGroup(
                    dev_id=dev_id,
                    n_expert=n_expert,
                    layers=[int(x) for x in layers],
                    split=split,
                    split_sum=split_sum,
                    host_bytes=host_bytes,
                    dev_host_bytes=dev_host_bytes,
                    alignment=alignment,
                    expert_sizes=[int(x) for x in expert_sizes],
                )
            )

        records: List[TraceRecord] = []
        while True:
            hdr = f.read(12)
            if strict and hdr and len(hdr) != 12:
                raise ValueError("partial route header")
            if not hdr or len(hdr) != 12:
                break
            il, n_used, n_ids = struct.unpack("<iii", hdr)
            if n_ids < 0:
                raise ValueError("negative route count")
            raw_ids = f.read(4 * n_ids)
            if len(raw_ids) != 4 * n_ids:
                if strict:
                    raise ValueError("partial route record")
                break
            ids = struct.unpack(f"<{n_ids}i", raw_ids)
            records.append(TraceRecord(layer=il, n_used=n_used, ids=ids))

    return TraceHeader(n_layer=n_layer, n_expert_used=n_expert_used, groups=groups), records


def _ggml_pad(x: int, n: int) -> int:
    if n <= 1:
        return x
    return ((x + n - 1) // n) * n


def alloc_size(g: TraceGroup, n_slots: int) -> int:
    """Exact mirror of alloc_size() in src/llama-moe-cache.cpp (includes +1 extra slot and alignment)."""
    alignment = max(1, g.alignment)
    return sum(_ggml_pad(es * (n_slots + 1), alignment) for es in g.expert_sizes)


def compute_group_slots(hdr: TraceHeader, budget_bytes: int) -> List[int]:
    """Exact mirror of the C++ per-device / per-group slot allocator in src/llama-moe-cache.cpp."""
    n_expert_used = hdr.n_expert_used
    by_dev: Dict[int, List[int]] = {}
    for ig, g in enumerate(hdr.groups):
        by_dev.setdefault(g.dev_id, []).append(ig)

    group_slots = [1] * len(hdr.groups)
    for dev_id, igs in by_dev.items():
        first = hdr.groups[igs[0]]
        dev_share = (first.split / first.split_sum) if first.split_sum > 0.0 else (1.0 / len(by_dev))
        dev_size = int(budget_bytes * dev_share)
        n_owned = first.n_expert
        dev_host_bytes = first.dev_host_bytes or sum(hdr.groups[ig].host_bytes for ig in igs) or 1

        def reserved_slots(n_ubatch: int) -> int:
            return min(n_ubatch * n_expert_used, n_owned)

        def reserve(n_ubatch: int) -> int:
            rs = reserved_slots(n_ubatch)
            return sum(alloc_size(hdr.groups[ig], rs) for ig in igs)

        n_max = max(1, (n_owned + n_expert_used - 1) // max(1, n_expert_used))
        n_ubatch_reserved = 1
        while n_ubatch_reserved < n_max and reserve(n_ubatch_reserved + 1) <= dev_size // 2:
            n_ubatch_reserved += 1

        rest = dev_size - min(dev_size, reserve(n_ubatch_reserved))
        for ig in igs:
            g = hdr.groups[ig]
            max_slots = len(g.layers) * g.n_expert
            n_slots = reserved_slots(n_ubatch_reserved)
            g_budget = alloc_size(g, n_slots) + int(rest * g.host_bytes / dev_host_bytes)
            while n_slots < max_slots and alloc_size(g, n_slots + 1) <= g_budget:
                n_slots += 1
            group_slots[ig] = max(1, n_slots)
    return group_slots


def compute_staging_bytes(hdr: TraceHeader) -> int:
    max_expert_size = 0
    for g in hdr.groups:
        for es in g.expert_sizes:
            if es > max_expert_size:
                max_expert_size = es
    return _ggml_pad(max(STAGING_MIN_BYTES, max_expert_size), 64)


def count_coalesced_jobs(fills: Sequence[Tuple[int, int]], expert_sizes: Sequence[int], staging_bytes: int) -> int:
    """Count transfer jobs matching src/llama-moe-cache.cpp coalescing rules.

    `fills` is a sequence of (expert, slot) sorted by expert (as produced by plan()).
    """
    if not fills:
        return 0
    total_jobs = 0
    n_fills = len(fills)
    for es in expert_sizes:
        max_run = max(1, staging_bytes // max(1, es))
        i = 0
        while i < n_fills:
            n = 1
            e0, s0 = fills[i]
            while i + n < n_fills and n < max_run and fills[i + n][0] == e0 + n and fills[i + n][1] == s0 + n:
                n += 1
            total_jobs += 1
            i += n
    return total_jobs


class ClassLRUSim:
    """Python mirror of llama_moe_cache_lru with optional ephemeral or whole-layer prefill policy."""

    N_CLASS = 8
    EPHEMERAL_LIST = 8
    HALF_LIFE = 128.0
    PREFILL_THOLD = 8

    def __init__(
        self,
        n_layer: int,
        n_expert: int,
        n_slots: int,
        policy: str = "ephemeral",
        group_layers: Sequence[int] | None = None,
    ) -> None:
        if policy not in ("standard", "ephemeral", "whole_layer"):
            raise ValueError(f"unknown policy: {policy}")
        self.n_expert = n_expert
        self.n_slots = n_slots
        self.policy = policy
        self.ephemeral_prefill = policy in ("ephemeral", "whole_layer")
        self.slot_of: Dict[Tuple[int, int], int] = {}
        self.key_of: List[Tuple[int, int] | None] = [None] * n_slots
        self.list_of: List[int] = [0] * n_slots
        self.order: List[List[int]] = [[] for _ in range(self.N_CLASS + 1)]
        self.order[0] = list(range(n_slots))
        self.crf: Dict[Tuple[int, int], float] = {}
        self.last_use: Dict[Tuple[int, int], int] = {}
        self.clock: List[int] = [0] * n_layer

        # Whole-layer retention: pin as many complete layers as fit while leaving at least
        # one full-layer streaming window for unpinned layers so prefill never evicts pinned layers.
        self.pinned_layers: set[int] = set()
        if policy == "whole_layer" and group_layers and n_expert > 0:
            full_layers_fit = n_slots // n_expert
            if full_layers_fit >= len(group_layers):
                self.pinned_layers = set(group_layers)
            elif full_layers_fit >= 2:
                # Keep (full_layers_fit - 1) complete layers pinned; 1 layer acts as the streaming window.
                self.pinned_layers = set(list(group_layers)[: full_layers_fit - 1])

    def _move(self, slot: int, dst: int) -> None:
        src = self.list_of[slot]
        self.order[src].remove(slot)
        self.order[dst].append(slot)
        self.list_of[slot] = dst

    def _class_of(self, key: Tuple[int, int]) -> int:
        return min(self.N_CLASS - 1, max(0, int(math.floor(math.log2(max(1.0, self.crf.get(key, 1.0)))))))

    def _use(self, il: int, key: Tuple[int, int]) -> None:
        now = self.clock[il]
        prev = self.last_use.get(key)
        if prev is None:
            self.crf[key] = 1.0
        else:
            dt = max(0, now - prev)
            self.crf[key] = self.crf[key] * math.pow(0.5, dt / self.HALF_LIFE) + 1.0
        self.last_use[key] = now

    def _candidate(self, list_idx: int, il: int, selected: set[int], reverse: bool = False) -> int:
        seq = reversed(self.order[list_idx]) if reverse else self.order[list_idx]
        for s in seq:
            k = self.key_of[s]
            if k is None:
                return s
            if k[0] == il and k[1] in selected:
                continue
            if self.policy == "whole_layer" and k[0] in self.pinned_layers and il not in self.pinned_layers:
                continue
            return s
        return -1

    def _victim(self, il: int, selected: set[int], is_prefill: bool) -> int:
        # 1. Free slots first
        for s in self.order[0]:
            if self.key_of[s] is None:
                return s

        # 2. Ephemeral prefill slots first (MRU for unpinned whole-layer streaming to avoid scan thrashing)
        if self.ephemeral_prefill:
            use_mru = self.policy == "whole_layer" and is_prefill and il not in self.pinned_layers
            eph = self._candidate(self.EPHEMERAL_LIST, il, selected, reverse=use_mru)
            if eph >= 0:
                return eph

        # 3. ClassLRU score across decode classes
        best_slot = -1
        best_score = -1.0
        for c in range(self.N_CLASS):
            cand = self._candidate(c, il, selected)
            if cand < 0:
                continue
            k = self.key_of[cand]
            assert k is not None
            age = max(1, self.clock[k[0]] - self.last_use.get(k, 0))
            score = math.ldexp(float(age), -c)
            if score > best_score:
                best_score = score
                best_slot = cand
        if best_slot >= 0:
            return best_slot

        # Fallback if all non-selected slots were protected pinned layers (e.g. decode pressure)
        for c in (self.EPHEMERAL_LIST, *range(self.N_CLASS)):
            for s in self.order[c]:
                k = self.key_of[s]
                if k is None or not (k[0] == il and k[1] in selected):
                    return s
        raise RuntimeError("no victim slot available")

    def step(self, il: int, ids: Sequence[int], n_tokens: int, advance: bool = True) -> Tuple[int, List[Tuple[int, int]]]:
        uniq = list(dict.fromkeys(ids))
        selected = set(uniq)
        if len(uniq) > self.n_slots:
            return 0, [(e, idx) for idx, e in enumerate(sorted(uniq))]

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
        fills: List[Tuple[int, int]] = []
        for e in misses:
            s = self._victim(il, selected, is_prefill)
            old_key = self.key_of[s]
            if old_key is not None:
                del self.slot_of[old_key]
            key = (il, e)
            self.key_of[s] = key
            self.slot_of[key] = s
            self._move(s, self.EPHEMERAL_LIST if is_prefill else self._class_of(key))
            fills.append((e, s))

        if advance and not is_prefill:
            self.clock[il] += n_tokens
        return hits, fills


def simulate_policy(
    hdr: TraceHeader,
    records: Sequence[TraceRecord],
    group_slots: Sequence[int],
    policy: str,
    staging_bytes: int,
) -> SimStats:
    layer_to_group: Dict[int, int] = {}
    for ig, g in enumerate(hdr.groups):
        for il in g.layers:
            layer_to_group[il] = ig

    sims = [
        ClassLRUSim(hdr.n_layer, g.n_expert, group_slots[ig], policy=policy, group_layers=g.layers)
        for ig, g in enumerate(hdr.groups)
    ]
    st = SimStats()
    for rec in records:
        ig = layer_to_group.get(rec.layer)
        if ig is None:
            continue
        g = hdr.groups[ig]
        h, fills = sims[ig].step(rec.layer, rec.ids, rec.n_tokens)
        m = len(fills)
        nbytes = m * g.expert_total_bytes
        njobs = count_coalesced_jobs(fills, g.expert_sizes, staging_bytes)
        if rec.n_tokens <= ClassLRUSim.PREFILL_THOLD:
            st.dec_hits += h
            st.dec_misses += m
            st.dec_bytes += nbytes
            st.dec_jobs += njobs
        else:
            st.pre_hits += h
            st.pre_misses += m
            st.pre_bytes += nbytes
            st.pre_jobs += njobs
    return st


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


def report_cache_sim(
    hdr: TraceHeader,
    records: List[TraceRecord],
    budget_mib: int,
    explicit_slots: Sequence[int] | None = None,
) -> None:
    group_slots = list(explicit_slots) if explicit_slots is not None else compute_group_slots(hdr, budget_mib * 1024 * 1024)
    if len(group_slots) != len(hdr.groups):
        raise ValueError(f"--group-slots expects {len(hdr.groups)} values, got {len(group_slots)}")
    staging_bytes = compute_staging_bytes(hdr)
    slots_desc = ",".join(str(s) for s in group_slots)
    print(f"  Budget={budget_mib} MiB | group_slots=[{slots_desc}] | staging={staging_bytes / (1024 * 1024):.1f} MiB")  # noqa: NP100

    for label, policy in [
        ("standard ClassLRU", "standard"),
        ("ephemeral prefill", "ephemeral"),
        ("whole-layer retain", "whole_layer"),
    ]:
        st = simulate_policy(hdr, records, group_slots, policy=policy, staging_bytes=staging_bytes)
        dec_rate = 100.0 * st.dec_hits / max(1, st.dec_hits + st.dec_misses)
        pre_rate = 100.0 * st.pre_hits / max(1, st.pre_hits + st.pre_misses)
        pre_mib = st.pre_bytes / (1024 * 1024)
        dec_mib = st.dec_bytes / (1024 * 1024)
        pre_avg_mib = pre_mib / max(1, st.pre_jobs)
        print(  # noqa: NP100
            f"    [{label:18s}] "
            f"decode hit={dec_rate:6.2f}% ({dec_mib:8.1f} MiB, {st.dec_jobs:6d} jobs) | "
            f"prefill hit={pre_rate:6.2f}% ({pre_mib:8.1f} MiB, {st.pre_jobs:6d} jobs, avg={pre_avg_mib:4.2f} MiB/job)"
        )


def replay_prompt(hdr: TraceHeader, records: Sequence[TraceRecord], slots: Sequence[int],
                  tokens: int, batch: int, stream: bool) -> Dict[str, int]:
    """The caller identifies a single complete prompt. MCT1 has no request boundaries."""
    k = hdr.n_expert_used
    groups = hdr.groups
    if tokens <= 0 or batch <= 0 or k <= 0 or len(slots) != len(groups) or min(slots, default=0) < k:
        raise ValueError("invalid prompt dimensions or insufficient slots")
    indices = {il: i for i, g in enumerate(groups) for il in g.layers}
    layers = sorted(indices)
    if (len(layers) != sum(len(g.layers) for g in groups) or len({g.dev_id for g in groups}) != 1
            or not layers or len(records) % len(layers) or layers[0] < 0 or layers[-1] >= hdr.n_layer):
        raise ValueError("expected complete single-device layer sweeps")
    routes: Dict[int, List[int]] = {il: [] for il in layers}
    for i, rec in enumerate(records):
        if (rec.layer != layers[i % len(layers)] or rec.n_used != k or len(rec.ids) % k or not rec.ids
                or rec.n_tokens != records[i - i % len(layers)].n_tokens
                or any(e < 0 or e >= groups[indices[rec.layer]].n_expert for e in rec.ids)):
            raise ValueError("inconsistent routes, layer order or pruned outputs")
        routes[rec.layer].extend(rec.ids)
    if any(len(ids) != tokens * k for ids in routes.values()):
        raise ValueError("trace must contain exactly the specified prompt")
    if not stream:
        for g, size in zip(groups, slots):
            if size < g.n_expert:
                batch = min(batch, size // k)
    sims = [ClassLRUSim(hdr.n_layer, g.n_expert, size) for g, size in zip(groups, slots)]
    staging = compute_staging_bytes(hdr)
    stats = dict(assignments=0, waves=0, fills=0, bytes=0, jobs=0)
    for start in range(0, tokens, batch):
        t = min(batch, tokens - start)
        for il in layers:
            ig = indices[il]
            sim, g = sims[ig], groups[ig]
            ids = routes[il][start * k:(start + t) * k]
            stats["assignments"] += len(ids)
            waves: List[List[int]] = []
            if min(t * k, g.n_expert) <= slots[ig]:
                waves.append(ids)
            else:
                counts: Dict[int, int] = {}
                for e in ids:
                    counts[e] = counts.get(e, 0) + 1
                rows = max(t, 1024)
                used = 0
                for e in sorted(counts, key=lambda x: ((il, x) not in sim.slot_of, x)):
                    count = counts[e]
                    if not waves or len(waves[-1]) == slots[ig] or used + count > rows:
                        waves.append([])
                        used = 0
                    waves[-1].append(e)
                    used += count
                    stats["waves"] += (count - 1) // rows
            for wi, wave in enumerate(waves):
                _, fills = sim.step(il, wave, t, advance=wi == len(waves) - 1)
                stats["waves"] += 1
                stats["fills"] += len(fills)
                stats["bytes"] += len(fills) * g.expert_total_bytes
                stats["jobs"] += count_coalesced_jobs(fills, g.expert_sizes, staging)
    return stats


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
        "--group-slots",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit per-group slot counts copied from llama_moe_cache startup logs (overrides --sizes-mib allocator)",
    )
    parser.add_argument(
        "--batches",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16],
        help="Batch sizes for decode amortization curve (default: 1 2 4 8 16)",
    )
    parser.add_argument("--prompt-tokens", type=int, help="Compare one isolated, complete prompt of this length")
    parser.add_argument("--ubatch", type=int, default=512, help="Requested microbatch for prompt comparison")
    args = parser.parse_args()

    hdr, records = read_trace(args.trace, strict=args.prompt_tokens is not None)
    if args.prompt_tokens is not None:
        for mib in ([0] if args.group_slots else args.sizes_mib):
            sizes = args.group_slots or compute_group_slots(hdr, mib << 20)
            if not args.group_slots and sum(alloc_size(g, n) for g, n in zip(hdr.groups, sizes)) > mib << 20:
                parser.error("budget below minimum cache size")
            for mode in (False, True):
                result = replay_prompt(hdr, records, sizes, args.prompt_tokens, args.ubatch, mode)
                print(f"slots={sizes} stream={mode} {result}")  # noqa: NP100
        return 0
    print(  # noqa: NP100
        f"Loaded trace: layers={hdr.n_layer}, n_expert_used={hdr.n_expert_used}, "
        f"groups={len(hdr.groups)}, records={len(records)}"
    )
    report_batch_curve(hdr, records, args.batches)
    print("\nCache policy comparison:")  # noqa: NP100
    if args.group_slots is not None:
        report_cache_sim(hdr, records, 0, explicit_slots=args.group_slots)
    else:
        for mib in args.sizes_mib:
            report_cache_sim(hdr, records, mib)
    return 0


if __name__ == "__main__":
    sys.exit(main())
