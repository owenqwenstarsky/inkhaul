# Worker tests without GPU: python3 -m unittest discover -s runpod/tests

import asyncio
import os
import json
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import diag  # noqa: E402
import handler  # noqa: E402
from resolve import ResolveError, resolve  # noqa: E402
from server import build_command  # noqa: E402

FAKE = str(HERE / "fake_llama_server.py")


def touch(root: Path, *names: str, size: int = 16) -> None:
    for n in names:
        p = root / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"\0" * size)


def make_cache(root: Path, repo: str, files: list, rev: str = "abc123", ref: bool = True) -> Path:
    d = root / ("models--" + repo.replace("/", "--"))
    snap = d / "snapshots" / rev
    snap.mkdir(parents=True)
    touch(snap, *files)
    if ref:
        (d / "refs").mkdir()
        (d / "refs" / "main").write_text(rev)
    return snap


SPLIT = [f"Qwen4-35B-A3B-Q4_K_M-0000{i}-of-00003.gguf" for i in (1, 2, 3)]


class ResolveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.env = {"HF_HUB_CACHE": str(self.root)}

    def tearDown(self):
        self.tmp.cleanup()

    def test_single_file(self):
        snap = make_cache(self.root, "me/m", ["m-Q4_K.gguf", "README.md"])
        f = resolve(self.env)
        self.assertEqual(f.repo, "me/m")
        self.assertEqual(f.main, snap / "m-Q4_K.gguf")
        self.assertIsNone(f.mmproj)

    def test_split_with_aux(self):
        snap = make_cache(self.root, "me/qwen4", SPLIT + ["mmproj-Qwen4-35B-A3B-Q8_0.gguf", "mtp-Qwen4-35B-A3B-Q8_0.gguf"])
        f = resolve(self.env)
        self.assertEqual(f.main, snap / SPLIT[0])
        self.assertEqual(len(f.shards), 3)
        self.assertEqual(f.mmproj, snap / "mmproj-Qwen4-35B-A3B-Q8_0.gguf")
        self.assertIsNone(f.draft)
        f = resolve({**self.env, "INKHAUL_DRAFT": "mtp-*", "INKHAUL_MMPROJ": "none"})
        self.assertEqual(f.draft, snap / "mtp-Qwen4-35B-A3B-Q8_0.gguf")
        self.assertIsNone(f.mmproj)

    def test_many_quants_need_glob(self):
        q8 = [s.replace("Q4_K_M", "Q8_0") for s in SPLIT]
        snap = make_cache(self.root, "me/qwen4", SPLIT + q8)
        with self.assertRaisesRegex(ResolveError, "INKHAUL_MODEL_FILE"):
            resolve(self.env)
        f = resolve({**self.env, "INKHAUL_MODEL_FILE": "*Q8_0*"})
        self.assertEqual(f.main, snap / q8[0])

    def test_missing_shard(self):
        make_cache(self.root, "me/qwen4", SPLIT[:2])
        with self.assertRaisesRegex(ResolveError, "missing"):
            resolve(self.env)

    def test_two_mmproj(self):
        make_cache(self.root, "me/m", ["m.gguf", "mmproj-a.gguf", "mmproj-b.gguf"])
        with self.assertRaisesRegex(ResolveError, "INKHAUL_MMPROJ"):
            resolve(self.env)
        self.assertIsNotNone(resolve({**self.env, "INKHAUL_MMPROJ": "mmproj-b*"}).mmproj)

    def test_repos(self):
        with self.assertRaisesRegex(ResolveError, "expected one cached model"):
            resolve(self.env)
        make_cache(self.root, "me/a", ["a.gguf"])
        snap_b = make_cache(self.root, "me/b", ["b.gguf"], ref=False)
        with self.assertRaisesRegex(ResolveError, "INKHAUL_MODEL_REPO"):
            resolve(self.env)
        self.assertEqual(resolve({**self.env, "INKHAUL_MODEL_REPO": "me/b"}).main, snap_b / "b.gguf")
        with self.assertRaisesRegex(ResolveError, "not found"):
            resolve({**self.env, "INKHAUL_MODEL_REPO": "me/c"})

    def test_no_cache(self):
        with self.assertRaisesRegex(ResolveError, "Model field"):
            resolve({"HF_HUB_CACHE": str(self.root / "nope")})

    def test_model_path(self):
        touch(self.root, *SPLIT)
        f = resolve({"INKHAUL_MODEL_PATH": str(self.root / SPLIT[0])})
        self.assertEqual(len(f.shards), 3)
        f = resolve({"INKHAUL_MODEL_PATH": str(self.root)})
        self.assertEqual(f.main, self.root / SPLIT[0])


class InputTest(unittest.TestCase):
    def test_forms(self):
        n = handler.normalize_input
        self.assertEqual(n({"openai_route": "/v1/chat/completions", "openai_input": {"a": 1}}), ("/v1/chat/completions", "POST", {"a": 1}))
        self.assertEqual(n({"openai_route": "/v1/models"}), ("/v1/models", "GET", None))
        self.assertEqual(n({"openai_route": "/v1/models", "openai_input": {}}), ("/v1/models", "GET", None))
        self.assertEqual(n({"route": "/completion", "body": {"prompt": "x"}}), ("/completion", "POST", {"prompt": "x"}))
        self.assertEqual(n({"route": "/props"}), ("/props", "GET", None))
        self.assertEqual(n({"route": "/slots", "method": "get"}), ("/slots", "GET", None))
        self.assertEqual(n({"messages": [], "max_tokens": 4}), ("/v1/chat/completions", "POST", {"messages": [], "max_tokens": 4}))
        self.assertEqual(n({"prompt": "hi"}), ("/v1/completions", "POST", {"prompt": "hi"}))
        with self.assertRaises(handler.InputError):
            n({"foo": 1})
        with self.assertRaises(handler.InputError):
            n("text")

    def test_split_sse(self):
        ev, rest = handler.split_sse("data: 1\n\ndata: 2\n\ndata: 3")
        self.assertEqual(ev, ["data: 1\n\n", "data: 2\n\n"])
        self.assertEqual(rest, "data: 3")


class CommandTest(unittest.TestCase):
    def test_build(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            touch(root, "m.gguf", "mmproj-x.gguf")
            files = resolve({"INKHAUL_MODEL_PATH": str(root)})
            env = {"LLAMA_ARG_CACHE_TYPE_K": "q8_0", "LLAMA_API_KEY": "s", "INKHAUL_SERVER_ARGS": "--jinja -lhc '2G'"}
            cmd, child = build_command(env, files, 9000)
            self.assertEqual(cmd[1:], ["-m", str(root / "m.gguf"), "--host", "127.0.0.1", "--port", "9000", "--jinja", "-lhc", "2G"])
            self.assertEqual(child["LLAMA_ARG_CACHE_TYPE_K"], "q8_0")
            self.assertEqual(child["LLAMA_ARG_MMPROJ"], str(root / "mmproj-x.gguf"))
            self.assertEqual(child["HF_HUB_OFFLINE"], "1")
            self.assertNotIn("LLAMA_API_KEY", child)
            _, child = build_command({"LLAMA_ARG_MMPROJ": "/other"}, files, 9000)
            self.assertEqual(child["LLAMA_ARG_MMPROJ"], "/other")

    def test_safe_env(self):
        e = diag.safe_env({"HF_TOKEN": "x", "LLAMA_ARG_CTX_SIZE": "1", "PATH": "/bin", "RUNPOD_AI_API_KEY": "y"})
        self.assertEqual(e, {"HF_TOKEN": "<hidden>", "LLAMA_ARG_CTX_SIZE": "1", "RUNPOD_AI_API_KEY": "<hidden>"})

    def test_diag_meminfo_and_keep_cache(self):
        m = diag.meminfo()
        self.assertIn("MemTotal", m)
        self.assertIn("cpus", m)
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "blob.bin"
            p.write_bytes(b"a" * (2 * 1024 * 1024))
            r_drop = diag.read_test(p, 1, 1024 * 1024, 0.2, 2 * 1024 * 1024, True, keep_cache=False)
            r_keep = diag.read_test(p, 1, 1024 * 1024, 0.2, 2 * 1024 * 1024, True, keep_cache=True)
            self.assertFalse(r_drop["keep_cache"])
            self.assertTrue(r_keep["keep_cache"])
            self.assertGreater(r_keep["mib_s"], 0)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


async def collect(worker, inp):
    return [x async for x in worker.handle({"id": "t", "input": inp})]


class WorkerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        snap = make_cache(self.root, "me/qwen4", SPLIT + ["mmproj-q.gguf"])
        self.snap = snap
        self.env = {
            "PATH": os.environ.get("PATH", ""),
            "HF_HUB_CACHE": str(self.root),
            "INKHAUL_SERVER_BIN": FAKE,
            "INKHAUL_SERVER_PORT": str(free_port()),
            "INKHAUL_STARTUP_TIMEOUT": "20",
            "INKHAUL_SERVER_ARGS": "--jinja",
            "LLAMA_ARG_N_PARALLEL": "3",
            "LLAMA_ARG_CACHE_TYPE_K": "q8_0",
            "LLAMA_ARG_ALIAS": "qwen4",
            "FAKE_LOAD_SECONDS": "1.5",
        }
        os.chmod(FAKE, 0o755)
        self.workers = []

    def tearDown(self):
        for w in self.workers:
            if w.server:
                w.server.stop()
            if w._session:
                asyncio.run(w._session.close())
        self.tmp.cleanup()

    def boot(self, **extra):
        w = handler.Worker({**self.env, **extra})
        self.workers.append(w)
        w.boot()
        return w

    def run_jobs(self, w, *inputs):
        async def go():
            try:
                return [await collect(w, i) for i in inputs]
            finally:
                if w._session:
                    await w._session.close()
        return asyncio.run(go())

    def test_proxy(self):
        t0 = time.time()
        w = self.boot()
        self.assertIsNone(w.startup_error)
        self.assertGreaterEqual(time.time() - t0, 1.4)  # waited through the 503s
        self.assertEqual(w.concurrency(1), 3)

        chat, stream, models, native, bad, state = self.run_jobs(
            w,
            {"openai_route": "/v1/chat/completions", "openai_input": {"messages": [{"role": "user", "content": "x"}]}},
            {"messages": [], "stream": True},
            {"openai_route": "/v1/models"},
            {"route": "/completion", "body": {"prompt": "p"}},
            {"route": "/nope", "body": {}},
            {"route": "/state"},
        )
        self.assertEqual(chat[0]["echo"]["model"], "qwen4")
        self.assertEqual(len(stream), 4)
        self.assertTrue(all(ev.endswith("\n\n") for ev in stream))
        self.assertIn("h\u00e9", stream[0])
        self.assertEqual(stream[-1], "data: [DONE]\n\n")
        self.assertEqual(models[0]["data"][0]["id"], "fake")
        self.assertEqual(native[0]["content"], "native")
        self.assertEqual(bad[0]["error"]["code"], 400)

        st = state[0]
        self.assertEqual(st["model"], str(self.snap / SPLIT[0]))
        self.assertEqual(st["extra"], ["--jinja"])
        self.assertEqual(st["env"]["LLAMA_ARG_CACHE_TYPE_K"], "q8_0")
        self.assertEqual(st["env"]["LLAMA_ARG_MMPROJ"], str(self.snap / "mmproj-q.gguf"))
        self.assertEqual(st["env"]["HF_HUB_OFFLINE"], "1")

    def test_restart(self):
        w = self.boot(FAKE_LOAD_SECONDS="0", INKHAUL_MAX_RESTARTS="1")
        assert w.server is not None
        pid = w.server.proc.pid
        try:
            urllib.request.urlopen(w.server.url + "/crash", timeout=5)
        except Exception:
            pass
        deadline = time.time() + 15
        while time.time() < deadline and (w.server.proc.pid == pid or not w.server.ready.is_set()):
            time.sleep(0.2)
        self.assertNotEqual(w.server.proc.pid, pid)
        (models,) = self.run_jobs(w, {"openai_route": "/v1/models", "openai_input": {}})
        self.assertEqual(models[0]["data"][0]["id"], "fake")
        self.assertEqual(w.server.restarts, 1)

    def test_startup_errors(self):
        w = self.boot(FAKE_EXIT_AT_START="1")
        self.assertIn("exited with code 3", w.startup_error)
        (out,) = self.run_jobs(w, {"prompt": "x"})
        self.assertEqual(out[0]["error"]["type"], "startup_error")

        w = self.boot(INKHAUL_MODEL_FILE="*Q2_K*")
        self.assertIn("expected one main GGUF", w.startup_error)
        self.assertIsNone(w.server)
        # diagnostics still work without a server
        (cfg, bad) = self.run_jobs(w, {"inkhaul_diag": "config"}, {"inkhaul_diag": "nope"})
        self.assertIn("expected one main GGUF", cfg[0]["config"]["model_error"])
        self.assertEqual(bad[0]["error"]["code"], 400)

    def test_diag_io(self):
        w = handler.Worker({"INKHAUL_MODEL_PATH": str(self.snap / SPLIT[0])})
        w.files = resolve(w.env)
        # one shard big enough for the read test
        with open(self.snap / SPLIT[1], "wb") as f:
            f.truncate(64 * 1024 * 1024)
        (out,) = self.run_jobs(w, {"inkhaul_diag": "io", "inkhaul_diag_opts": {
            "threads": [2], "block_mib": [1], "seconds": 0.5, "max_gib": 0.03, "scratch_gib": 0.03, "scratch_dir": self.tmp.name}})
        io = out[0]["io"]
        self.assertEqual(io["file"], str(self.snap / SPLIT[1]))
        self.assertEqual([t["pattern"] for t in io["tests"]], ["seq", "random"])
        self.assertGreater(io["tests"][1]["gib"], 0)
        self.assertIn("write_mib_s", io["container_disk"])


class SdkTest(unittest.TestCase):
    # the real runpod SDK (local API server) in front of the handler and the fake server
    def test_runsync(self):
        try:
            import runpod  # noqa: F401
        except ImportError:
            self.skipTest("runpod SDK not installed")
        with tempfile.TemporaryDirectory() as t:
            make_cache(Path(t), "me/q", ["q-Q4_K_M.gguf"])
            api_port = free_port()
            env = {**os.environ, "HF_HUB_CACHE": t, "INKHAUL_SERVER_BIN": FAKE, "INKHAUL_SERVER_PORT": str(free_port()),
                   "LLAMA_ARG_ALIAS": "q", "LLAMA_ARG_N_PARALLEL": "2"}
            proc = subprocess.Popen([sys.executable, str(HERE.parent / "handler.py"), "--rp_serve_api", "--rp_api_port", str(api_port)],
                                    env=env, cwd=t, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                url = f"http://127.0.0.1:{api_port}/runsync"

                def runsync(inp):
                    req = urllib.request.Request(url, data=json.dumps({"input": inp}).encode(), headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=20) as r:
                        return json.loads(r.read())

                deadline = time.time() + 30
                while True:
                    try:
                        out = runsync({"messages": [], "stream": True})
                        break
                    except OSError:
                        if time.time() > deadline or proc.poll() is not None:
                            raise
                        time.sleep(0.3)
                self.assertEqual(out["status"], "COMPLETED")
                self.assertEqual(out["output"][-1], "data: [DONE]\n\n")
                self.assertIn("h\u00e9", out["output"][0])
                out = runsync({"openai_route": "/v1/chat/completions", "openai_input": {"messages": []}})
                self.assertEqual(out["output"][0]["echo"]["model"], "q")
            finally:
                proc.terminate()
                proc.wait(timeout=10)
            # the worker stops its server on SIGTERM
            time.sleep(1)
            r = subprocess.run(["pgrep", "-f", f"{FAKE}.*{env['INKHAUL_SERVER_PORT']}"], capture_output=True)
            self.assertEqual(r.returncode, 1, "fake llama-server still running")


if __name__ == "__main__":
    unittest.main()
