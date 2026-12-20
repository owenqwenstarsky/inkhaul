# Find the model files of a Runpod cached model (HF cache layout).

from __future__ import annotations

import fnmatch
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_HF_CACHE = "/runpod-volume/huggingface-cache/hub"

_SPLIT_RE = re.compile(r"^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<n>\d{5})\.gguf$", re.IGNORECASE)
_AUX_PREFIXES = ("mmproj-", "mtp-")


class ResolveError(RuntimeError):
    pass


@dataclass
class ModelFiles:
    repo: str | None
    snapshot: Path | None
    main: Path
    shards: list[Path] = field(default_factory=list)
    mmproj: Path | None = None
    draft: Path | None = None

    def total_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.shards)

    def to_json(self) -> dict:
        return {
            "repo": self.repo,
            "snapshot": str(self.snapshot) if self.snapshot else None,
            "main": str(self.main),
            "shards": [str(p) for p in self.shards],
            "shard_bytes": [p.stat().st_size for p in self.shards],
            "mmproj": str(self.mmproj) if self.mmproj else None,
            "draft": str(self.draft) if self.draft else None,
        }


def hf_cache_root(env: dict[str, str]) -> Path:
    return Path(env.get("HF_HUB_CACHE") or DEFAULT_HF_CACHE)


def find_snapshot(cache_root: Path, repo: str | None) -> tuple[str, Path]:
    if not cache_root.is_dir():
        raise ResolveError(f"no HF cache at {cache_root}: is a cached model set in the endpoint's Model field?")

    if repo:
        repo_dir = cache_root / ("models--" + repo.replace("/", "--"))
        if not repo_dir.is_dir():
            found = sorted(d.name for d in cache_root.glob("models--*"))
            raise ResolveError(f"cached model {repo} not found in {cache_root}, found: {found}")
    else:
        dirs = sorted(d for d in cache_root.glob("models--*") if d.is_dir())
        if len(dirs) != 1:
            raise ResolveError(f"expected one cached model in {cache_root}, found {[d.name for d in dirs]}: set INKHAUL_MODEL_REPO")
        repo_dir = dirs[0]
        repo = repo_dir.name[len("models--"):].replace("--", "/", 1)

    snaps = repo_dir / "snapshots"
    ref = repo_dir / "refs" / "main"
    if ref.is_file():
        snap = snaps / ref.read_text().strip()
        if snap.is_dir():
            return repo, snap

    cands = sorted((d for d in snaps.glob("*") if d.is_dir()), key=lambda d: d.stat().st_mtime, reverse=True)
    if not cands:
        raise ResolveError(f"no snapshot in {snaps}")
    return repo, cands[0]


def _match(rel: str, pattern: str) -> bool:
    return fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(os.path.basename(rel), pattern)


def _is_aux(name: str) -> bool:
    return name.lower().startswith(_AUX_PREFIXES)


def _pick_one(snap: Path, ggufs: list[str], pattern: str, what: str) -> Path:
    hits = [r for r in ggufs if _match(r, pattern)]
    if len(hits) != 1:
        raise ResolveError(f"{what}: expected one file matching '{pattern}' in {snap}, found {hits}")
    return snap / hits[0]


def pick_files(snap: Path, model_glob: str | None, mmproj: str, draft: str) -> tuple[Path, list[Path], Path | None, Path | None]:
    ggufs = sorted(str(p.relative_to(snap)) for p in snap.rglob("*.gguf"))
    mains = [r for r in ggufs if not _is_aux(os.path.basename(r))]
    if model_glob:
        mains = [r for r in mains if _match(r, model_glob)]

    # group split files by prefix
    groups: dict[str, list[str]] = {}
    for r in mains:
        m = _SPLIT_RE.match(r)
        groups.setdefault(m.group("prefix") if m else r, []).append(r)

    if len(groups) != 1:
        raise ResolveError(
            f"expected one main GGUF in {snap} (glob: {model_glob or '*'}), found {sorted(groups)}: set INKHAUL_MODEL_FILE"
        )

    shards = sorted(next(iter(groups.values())))
    m = _SPLIT_RE.match(shards[0])
    if m:
        n = int(m.group("n"))
        want = [f"{m.group('prefix')}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]
        missing = [w for w in want if w not in shards]
        if missing:
            raise ResolveError(f"split files missing in {snap}: {missing}")
        shards = want

    mmproj_path = None
    if mmproj == "auto":
        cands = [r for r in ggufs if os.path.basename(r).lower().startswith("mmproj-")]
        if len(cands) > 1:
            raise ResolveError(f"several mmproj files in {snap}: {cands}, set INKHAUL_MMPROJ")
        if cands:
            mmproj_path = snap / cands[0]
    elif mmproj != "none":
        mmproj_path = _pick_one(snap, ggufs, mmproj, "INKHAUL_MMPROJ")

    draft_path = None
    if draft != "none":
        draft_path = _pick_one(snap, ggufs, draft, "INKHAUL_DRAFT")

    return snap / shards[0], [snap / s for s in shards], mmproj_path, draft_path


def resolve(env: dict[str, str]) -> ModelFiles:
    mmproj = env.get("INKHAUL_MMPROJ") or "auto"
    draft = env.get("INKHAUL_DRAFT") or "none"

    path = env.get("INKHAUL_MODEL_PATH")
    if path:
        p = Path(path)
        if p.is_dir():
            main, shards, mmp, drf = pick_files(p, env.get("INKHAUL_MODEL_FILE"), mmproj, draft)
            return ModelFiles(None, p, main, shards, mmp, drf)
        if not p.is_file():
            raise ResolveError(f"INKHAUL_MODEL_PATH {p} does not exist")
        m = _SPLIT_RE.match(p.name)
        glob = f"{m.group('prefix')}-*-of-{m.group('n')}.gguf" if m else p.name
        _, shards, mmp, drf = pick_files(p.parent, glob, mmproj, draft)
        return ModelFiles(None, None, shards[0], shards, mmp, drf)

    repo, snap = find_snapshot(hf_cache_root(env), env.get("INKHAUL_MODEL_REPO"))
    main, shards, mmp, drf = pick_files(snap, env.get("INKHAUL_MODEL_FILE"), mmproj, draft)
    return ModelFiles(repo, snap, main, shards, mmp, drf)
