# Start, watch and restart llama-server for the worker.

from __future__ import annotations

import json
import logging
import os
import shlex
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from resolve import ModelFiles

log = logging.getLogger("inkhaul.server")

DEFAULT_BIN = "/app/llama-server"
DEFAULT_PORT = 8081


def local_copy(files: ModelFiles, dst_dir: Path) -> ModelFiles:
    # copy the model to the container disk, for hosts where the cache mount is slow
    dst_dir.mkdir(parents=True, exist_ok=True)

    def cp(src: Path) -> Path:
        dst = dst_dir / src.name
        size = src.stat().st_size
        if dst.exists() and dst.stat().st_size == size:
            return dst
        t0 = time.perf_counter()
        tmp = dst.with_suffix(dst.suffix + ".part")
        shutil.copyfile(src, tmp)
        tmp.rename(dst)
        dt = time.perf_counter() - t0
        log.info("copied %s (%.1f GiB) in %.1f s, %.0f MiB/s", src.name, size / 2**30, dt, size / 2**20 / max(dt, 1e-6))
        return dst

    shards = [cp(p) for p in files.shards]
    mmproj = cp(files.mmproj) if files.mmproj else None
    draft = cp(files.draft) if files.draft else None
    return ModelFiles(files.repo, dst_dir, shards[0], shards, mmproj, draft)


def build_command(env: dict[str, str], files: ModelFiles, port: int) -> tuple[list[str], dict[str, str]]:
    exe = env.get("INKHAUL_SERVER_BIN") or DEFAULT_BIN
    cmd = [exe, "-m", str(files.main), "--host", "127.0.0.1", "--port", str(port)]
    cmd += shlex.split(env.get("INKHAUL_SERVER_ARGS", ""))

    child = dict(env)
    child["HF_HUB_OFFLINE"] = "1"
    if files.mmproj is not None and "LLAMA_ARG_MMPROJ" not in env:
        child["LLAMA_ARG_MMPROJ"] = str(files.mmproj)
    if files.draft is not None and "LLAMA_ARG_SPEC_DRAFT_MODEL" not in env:
        child["LLAMA_ARG_SPEC_DRAFT_MODEL"] = str(files.draft)
    # the server is only reachable from this container, the endpoint checks the Runpod API key
    child.pop("LLAMA_API_KEY", None)
    return cmd, child


class LlamaServer:
    def __init__(self, cmd: list[str], env: dict[str, str], port: int, startup_timeout: float, max_restarts: int):
        self.cmd = cmd
        self.env = env
        self.port = port
        self.url = f"http://127.0.0.1:{port}"
        self.startup_timeout = startup_timeout
        self.max_restarts = max_restarts
        self.proc: subprocess.Popen | None = None
        self.ready = threading.Event()
        self.fatal: str | None = None
        self.restarts = 0
        self.props: dict = {}
        self._stopping = False

    def _get(self, path: str, timeout: float = 5) -> tuple[int, bytes]:
        try:
            with urllib.request.urlopen(self.url + path, timeout=timeout) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read()
        except (urllib.error.URLError, OSError):
            return 0, b""

    def _launch(self) -> bool:
        log.info("starting: %s", shlex.join(self.cmd))
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(self.cmd, env=self.env)
        deadline = t0 + self.startup_timeout
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                self.fatal = f"llama-server exited with code {self.proc.returncode} during startup, see the worker log"
                return False
            status, _ = self._get("/health")
            if status == 200:
                _, body = self._get("/props")
                try:
                    self.props = json.loads(body)
                except ValueError:
                    self.props = {}
                log.info("llama-server ready in %.1f s, slots: %s", time.perf_counter() - t0, self.props.get("total_slots"))
                self.fatal = None
                self.ready.set()
                return True
            time.sleep(1)
        self.fatal = f"llama-server not ready after {self.startup_timeout:.0f} s (INKHAUL_STARTUP_TIMEOUT)"
        self.proc.kill()
        return False

    def start(self) -> bool:
        ok = self._launch()
        if ok:
            threading.Thread(target=self._watch, daemon=True).start()
        return ok

    def _watch(self) -> None:
        while not self._stopping:
            assert self.proc is not None
            code = self.proc.wait()
            if self._stopping:
                return
            self.ready.clear()
            log.error("llama-server exited with code %s", code)
            if self.restarts >= self.max_restarts:
                self.fatal = f"llama-server exited {self.restarts + 1} times, stopping the worker"
                log.error(self.fatal)
                # let the jobs in flight report the error, then exit so Runpod replaces the worker
                time.sleep(5)
                os._exit(1)
            self.restarts += 1
            self.fatal = "llama-server is restarting"
            if not self._launch():
                log.error("restart failed: %s", self.fatal)
                time.sleep(5)
                os._exit(1)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def slots(self) -> int:
        try:
            return max(1, int(self.props.get("total_slots", 1)))
        except (TypeError, ValueError):
            return 1

    def stop(self) -> None:
        self._stopping = True
        if self.alive():
            assert self.proc is not None
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
