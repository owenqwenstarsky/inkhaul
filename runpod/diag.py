# Worker diagnostics: storage, GPU and config probes, run as Runpod jobs.

from __future__ import annotations

import ctypes
import os
import random
import subprocess
import threading
import time
from pathlib import Path

MiB = 1024 * 1024
GiB = 1024 * MiB

_SECRET_WORDS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")


def safe_env(env: dict[str, str]) -> dict[str, str]:
    out = {}
    for k, v in sorted(env.items()):
        if not k.startswith(("LLAMA_", "INKHAUL_", "RUNPOD_", "HF_", "CUDA_", "NVIDIA_")):
            continue
        out[k] = "<hidden>" if any(w in k.upper() for w in _SECRET_WORDS) else v
    return out


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def mount_of(path: Path) -> dict | None:
    # longest mount point that is a prefix of the real path
    real = os.path.realpath(path)
    best = None
    try:
        lines = Path("/proc/self/mounts").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        parts = line.split()
        if len(parts) < 4:
            continue
        dev, mnt, fstype, opts = parts[:4]
        mnt = mnt.replace("\\040", " ")
        if real == mnt or real.startswith(mnt.rstrip("/") + "/"):
            if best is None or len(mnt) > len(best["mount"]):
                best = {"device": dev, "mount": mnt, "fstype": fstype, "options": opts}
    if best:
        st = os.statvfs(best["mount"])
        best["size_gib"] = round(st.f_blocks * st.f_frsize / GiB, 1)
        best["free_gib"] = round(st.f_bavail * st.f_frsize / GiB, 1)
        d = path if path.is_dir() else path.parent
        best["writable"] = os.access(d, os.W_OK)
        best["options"] = best["options"][:300]
        dev = os.path.basename(best["device"])
        rot = _read(f"/sys/class/block/{dev}/queue/rotational")
        if rot is not None:
            best["rotational"] = rot == "1"
    return best


def _cgroup_mem() -> dict:
    cg = Path("/sys/fs/cgroup")
    out: dict = {}
    cur = _read(str(cg / "memory.current"))
    if cur is not None and cur.isdigit():
        out["memory_current_gib"] = round(int(cur) / GiB, 2)
    stat_text = _read(str(cg / "memory.stat"))
    if stat_text:
        want = ("anon", "file", "shmem", "active_file", "inactive_file", "kernel")
        stat_out = {}
        for line in stat_text.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] in want and parts[1].isdigit():
                stat_out[parts[0] + "_gib"] = round(int(parts[1]) / GiB, 2)
        if stat_out:
            out["memory_stat"] = stat_out
    events_text = _read(str(cg / "memory.events"))
    if events_text:
        ev_out = {}
        for line in events_text.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].isdigit():
                ev_out[parts[0]] = int(parts[1])
        if ev_out:
            out["memory_events"] = ev_out
    return out


def meminfo() -> dict:
    out: dict = {}
    for line in (_read("/proc/meminfo") or "").splitlines():
        k, _, v = line.partition(":")
        if k in ("MemTotal", "MemAvailable", "Cached", "Shmem"):
            out[k] = round(int(v.split()[0]) / (1024 * 1024), 1)
    out["cgroup_memory_max"] = _read("/sys/fs/cgroup/memory.max")
    cg = _cgroup_mem()
    if cg:
        out["cgroup"] = cg
    out["cpus"] = os.cpu_count()
    try:
        out["cpus_usable"] = len(os.sched_getaffinity(0))
    except AttributeError:
        pass
    return out


def config(env: dict[str, str], files=None, err: str | None = None) -> dict:
    out: dict = {"env": safe_env(env), "memory_gib": meminfo()}
    out["mounts"] = [
        line[:300] for line in (_read("/proc/self/mounts") or "").splitlines()
        if "/runpod-volume" in line or " / " in line
    ]
    if files is not None:
        out["model"] = files.to_json()
        out["model_mount"] = mount_of(files.main)
    if err:
        out["model_error"] = err
    out["container_disk"] = mount_of(Path("/tmp"))
    return out


# ---------------------------------------------------------------- gpu

def _cuda_h2d(size: int, iters: int) -> dict:
    try:
        cuda = ctypes.CDLL("libcudart.so.12")
    except OSError as e:
        return {"error": f"libcudart not found: {e}"}
    host = ctypes.c_void_p()
    dev = ctypes.c_void_p()
    if cuda.cudaMallocHost(ctypes.byref(host), ctypes.c_size_t(size)) != 0:
        return {"error": "cudaMallocHost failed"}
    try:
        if cuda.cudaMalloc(ctypes.byref(dev), ctypes.c_size_t(size)) != 0:
            return {"error": "cudaMalloc failed"}
        try:
            cuda.cudaMemcpy(dev, host, ctypes.c_size_t(size), 1)  # warm up, H2D
            cuda.cudaDeviceSynchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                if cuda.cudaMemcpy(dev, host, ctypes.c_size_t(size), 1) != 0:
                    return {"error": "cudaMemcpy failed"}
            cuda.cudaDeviceSynchronize()
            dt = time.perf_counter() - t0
            return {"pinned_h2d_gb_s": round(size * iters / dt / 1e9, 2)}
        finally:
            cuda.cudaFree(dev)
    finally:
        cuda.cudaFreeHost(host)


def gpu() -> dict:
    out: dict = {}
    q = "name,memory.total,driver_version,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max"
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        out["nvidia_smi"] = r.stdout.strip().splitlines()
        head = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout
        for line in head.splitlines():
            if "CUDA Version" in line:
                out["header"] = line.strip(" |")
                break
    except (OSError, subprocess.SubprocessError) as e:
        out["nvidia_smi_error"] = str(e)
    out.update(_cuda_h2d(256 * MiB, 8))
    return out


# ---------------------------------------------------------------- io

def _fadvise(fd: int, off: int, n: int, advice: int) -> None:
    try:
        os.posix_fadvise(fd, off, n, advice)
    except (AttributeError, OSError):
        pass


def _drop(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        _fadvise(fd, 0, 0, getattr(os, "POSIX_FADV_DONTNEED", 4))
    finally:
        os.close(fd)


class _ReadState:
    def __init__(self) -> None:
        self.bytes = 0
        self.next = 0
        self.lat: list[float] = []


def read_test(path: Path, threads: int, block: int, seconds: float, max_bytes: int, sequential: bool, keep_cache: bool = False) -> dict:
    # same read pattern as LongHaul misses: pread into a staging buffer, readahead off, drop each range after the read
    # when keep_cache=True, matches LLAMA_LONGHAUL_KEEP_CACHE=1 (no fadvise drop or random hint)
    size = path.stat().st_size
    if size < block:
        return {"error": f"{path} smaller than one block"}
    if not keep_cache:
        _drop(path)
    fd = os.open(path, os.O_RDONLY)
    if not keep_cache:
        _fadvise(fd, 0, 0, getattr(os, "POSIX_FADV_RANDOM", 1))
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", 4)
    lock = threading.Lock()
    st = _ReadState()
    deadline = time.perf_counter() + seconds
    nblocks = size // block

    def worker(seed: int) -> None:
        rng = random.Random(seed)
        buf = bytearray(block)
        while time.perf_counter() < deadline:
            with lock:
                if st.bytes >= max_bytes:
                    return
                if sequential:
                    off = st.next
                    st.next = (off + block) % (nblocks * block)
                else:
                    off = rng.randrange(nblocks) * block
            t = time.perf_counter()
            n = os.preadv(fd, [buf], off)
            dt = time.perf_counter() - t
            if not keep_cache:
                _fadvise(fd, off, block, dontneed)
            with lock:
                st.bytes += n
                st.lat.append(dt)

    t0 = time.perf_counter()
    ts = [threading.Thread(target=worker, args=(i,)) for i in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    dt = time.perf_counter() - t0
    os.close(fd)

    lat = sorted(st.lat)
    res = {
        "pattern": "seq" if sequential else "random",
        "keep_cache": keep_cache,
        "threads": threads,
        "block_mib": block / MiB,
        "gib": round(st.bytes / GiB, 2),
        "seconds": round(dt, 2),
        "mib_s": round(st.bytes / MiB / dt, 1) if dt > 0 else 0,
    }
    if lat:
        res["lat_ms_p50"] = round(lat[len(lat) // 2] * 1000, 2)
        res["lat_ms_p99"] = round(lat[min(len(lat) - 1, int(len(lat) * 0.99))] * 1000, 2)
    return res


def _write_scratch(path: Path, size: int) -> float:
    buf = os.urandom(8 * MiB)
    t0 = time.perf_counter()
    with open(path, "wb") as f:
        for _ in range(size // len(buf)):
            f.write(buf)
        f.flush()
        os.fsync(f.fileno())
    return size / MiB / (time.perf_counter() - t0)


def io(files, opts: dict) -> dict:
    threads = opts.get("threads", [1, 4, 8])
    blocks = [int(b * MiB) for b in opts.get("block_mib", [8])]
    seconds = float(opts.get("seconds", 8))
    max_bytes = int(float(opts.get("max_gib", 6)) * GiB)
    keep_cache = bool(opts.get("keep_cache", False))

    out: dict = {"tests": []}
    if files is not None:
        # the largest shard holds the experts
        target = max(files.shards, key=lambda p: p.stat().st_size)
        out["file"] = str(target)
        out["file_gib"] = round(target.stat().st_size / GiB, 2)
        out["tests"].append(read_test(target, 4, 8 * MiB, seconds, max_bytes, True, keep_cache=keep_cache))
        for b in blocks:
            for t in threads:
                out["tests"].append(read_test(target, t, b, seconds, max_bytes, False, keep_cache=keep_cache))

    if opts.get("container_disk", True):
        scratch = Path(opts.get("scratch_dir", "/tmp")) / "inkhaul-io-test.bin"
        try:
            size = int(float(opts.get("scratch_gib", 4)) * GiB)
            cd: dict = {"path": str(scratch), "write_mib_s": round(_write_scratch(scratch, size), 1), "tests": []}
            for t in (1, 4):
                cd["tests"].append(read_test(scratch, t, 8 * MiB, seconds, max_bytes, False, keep_cache=keep_cache))
            out["container_disk"] = cd
        except OSError as e:
            out["container_disk"] = {"error": str(e)}
        finally:
            scratch.unlink(missing_ok=True)
    return out
