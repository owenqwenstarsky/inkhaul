# Runpod queue worker for InkHaul: runs llama-server and proxies jobs to it.

from __future__ import annotations

import asyncio
import atexit
import codecs
import json
import logging
import os
import signal
import sys
from pathlib import Path
from typing import Any, AsyncIterator

import diag
from resolve import ModelFiles, ResolveError, resolve
from server import DEFAULT_PORT, LlamaServer, build_command, local_copy

log = logging.getLogger("inkhaul")

CHAT_ROUTE = "/v1/chat/completions"
COMPLETIONS_ROUTE = "/v1/completions"
_ROUTING_KEYS = ("openai_route", "openai_input", "route", "method", "body", "inkhaul_diag", "inkhaul_diag_opts")


class InputError(ValueError):
    pass


def normalize_input(inp: Any) -> tuple[str, str, Any]:
    # returns (route, method, body), same input forms as runpod-workers/worker-vllm
    if not isinstance(inp, dict):
        raise InputError("job input must be an object")

    if "openai_route" in inp or "openai_input" in inp:
        route = inp.get("openai_route") or CHAT_ROUTE
        # Runpod's OpenAI route sends openai_input {} for GET routes such as /v1/models
        body = inp.get("openai_input") or None
        return route, "POST" if body is not None else "GET", body

    if "route" in inp:
        body = inp.get("body")
        method = (inp.get("method") or ("POST" if body is not None else "GET")).upper()
        return inp["route"], method, body

    body = {k: v for k, v in inp.items() if k not in _ROUTING_KEYS}
    if "messages" in inp:
        return CHAT_ROUTE, "POST", body
    if "prompt" in inp:
        return COMPLETIONS_ROUTE, "POST", body

    raise InputError("job input needs openai_route/openai_input, route/body, messages, prompt or inkhaul_diag")


def wants_stream(body: Any) -> bool:
    return isinstance(body, dict) and body.get("stream") is True


def error_obj(message: str, kind: str = "worker_error", code: int = 500) -> dict:
    return {"error": {"message": message, "type": kind, "code": code}}


def split_sse(buf: str) -> tuple[list[str], str]:
    # complete SSE events (with their blank-line terminator) and the rest
    events = []
    while True:
        i = buf.find("\n\n")
        if i < 0:
            return events, buf
        events.append(buf[: i + 2])
        buf = buf[i + 2:]


class Worker:
    def __init__(self, env: dict[str, str]):
        self.env = env
        self.files: ModelFiles | None = None
        self.server: LlamaServer | None = None
        self.startup_error: str | None = None
        self.alias = env.get("LLAMA_ARG_ALIAS")
        self.timeout = float(env.get("INKHAUL_REQUEST_TIMEOUT", "3600"))
        self._session = None

    def boot(self) -> None:
        log.info("inkhaul-runpod image revision %s", self.env.get("INKHAUL_IMAGE_REVISION", "unknown"))
        try:
            self.files = resolve(self.env)
        except ResolveError as e:
            self.startup_error = str(e)
            log.error("model: %s", e)
            return
        log.info("model: %s", json.dumps(self.files.to_json()))

        if self.env.get("INKHAUL_LOCAL_COPY", "0") == "1":
            self.files = local_copy(self.files, Path(self.env.get("INKHAUL_LOCAL_DIR", "/tmp/inkhaul-model")))

        if self.alias is None:
            self.alias = self.files.main.name

        port = int(self.env.get("INKHAUL_SERVER_PORT", DEFAULT_PORT))
        cmd, child_env = build_command(self.env, self.files, port)
        llama_env = {k: v for k, v in child_env.items() if k.startswith(("LLAMA_", "GGML_", "CUDA_"))}
        log.info("server env: %s", json.dumps(diag.safe_env(llama_env)))

        self.server = LlamaServer(
            cmd, child_env, port,
            startup_timeout=float(self.env.get("INKHAUL_STARTUP_TIMEOUT", "900")),
            max_restarts=int(self.env.get("INKHAUL_MAX_RESTARTS", "2")),
        )
        if not self.server.start():
            self.startup_error = self.server.fatal

    def concurrency(self, _current: int) -> int:
        override = self.env.get("INKHAUL_CONCURRENCY")
        if override:
            return max(1, int(override))
        return self.server.slots() if self.server and self.server.ready.is_set() else 1

    async def session(self):
        import aiohttp

        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout, sock_connect=10),
                connector=aiohttp.TCPConnector(limit=0),
            )
        return self._session

    async def run_diag(self, inp: dict) -> dict:
        what = inp.get("inkhaul_diag")
        opts = inp.get("inkhaul_diag_opts") or {}
        out: dict = {}
        if what in ("config", "all"):
            out["config"] = diag.config(self.env, self.files, self.startup_error)
            if self.server is not None:
                out["config"]["server"] = {
                    "ready": self.server.ready.is_set(), "restarts": self.server.restarts, "props": self.server.props,
                }
        if what in ("gpu", "all"):
            out["gpu"] = await asyncio.to_thread(diag.gpu)
        if what in ("io", "all"):
            out["io"] = await asyncio.to_thread(diag.io, self.files, opts)
        if not out:
            raise InputError("inkhaul_diag must be config, gpu, io or all")
        log.info("diag %s: %s", what, json.dumps(out))
        return out

    async def wait_ready(self) -> str | None:
        if self.startup_error:
            return self.startup_error
        assert self.server is not None
        if not self.server.ready.is_set():
            ok = await asyncio.to_thread(self.server.ready.wait, self.server.startup_timeout)
            if not ok:
                return self.server.fatal or "llama-server is not ready"
        return None

    async def handle(self, job: dict) -> AsyncIterator[Any]:
        inp = job.get("input") or {}
        try:
            if isinstance(inp, dict) and inp.get("inkhaul_diag"):
                yield await self.run_diag(inp)
                return
            route, method, body = normalize_input(inp)
        except InputError as e:
            yield error_obj(str(e), "invalid_request_error", 400)
            return

        err = await self.wait_ready()
        if err:
            yield error_obj(err, "startup_error", 503)
            return
        assert self.server is not None

        if method == "POST" and isinstance(body, dict) and "model" not in body and self.alias:
            body["model"] = self.alias

        import aiohttp

        sess = await self.session()
        try:
            async with sess.request(method, self.server.url + route, json=body if method != "GET" else None) as resp:
                if resp.status >= 400:
                    text = await resp.text()
                    log.warning("%s %s -> %d: %s", method, route, resp.status, text[:2000])
                    try:
                        data = json.loads(text)
                    except ValueError:
                        data = None
                    if isinstance(data, dict) and isinstance(data.get("error"), dict):
                        yield data
                    else:
                        yield error_obj(text or resp.reason or "error", "upstream_error", resp.status)
                    return

                if wants_stream(body):
                    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
                    buf = ""
                    async for chunk in resp.content.iter_any():
                        events, buf = split_sse(buf + dec.decode(chunk))
                        for ev in events:
                            yield ev
                    buf += dec.decode(b"", final=True)
                    if buf.strip():
                        yield buf
                    return

                text = await resp.text()
                try:
                    yield json.loads(text)
                except ValueError:
                    yield text
        except asyncio.TimeoutError:
            yield error_obj(f"request timed out after {self.timeout:.0f} s (INKHAUL_REQUEST_TIMEOUT)", "timeout", 504)
        except aiohttp.ClientError as e:
            msg = f"llama-server request failed: {e}"
            if not self.server.alive():
                msg += " (llama-server exited, it is being restarted)"
            yield error_obj(msg, "upstream_error", 502)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    import runpod

    worker = Worker(dict(os.environ))
    worker.boot()
    if worker.server is not None:
        atexit.register(worker.server.stop)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    async def handler(job):
        async for out in worker.handle(job):
            yield out

    runpod.serverless.start({
        "handler": handler,
        "concurrency_modifier": worker.concurrency,
        "return_aggregate_stream": True,
    })


if __name__ == "__main__":
    main()
