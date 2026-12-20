#!/usr/bin/env python3
# Copy only the files one deployment needs from a HF repo into a new repo, for Runpod cached models.
#
#   HF_TOKEN=... python3 runpod/make_slim_repo.py --src ggml-org/Qwen4-35B-A3B-GGUF \
#       --include "*Q4_K_M-*" --include "mmproj-*" --include "mtp-*Q8_0*" --dst you/Qwen4-35B-A3B-Q4_K_M-inkhaul

from __future__ import annotations

import argparse
import fnmatch
import logging
import os
import re
import sys
from pathlib import Path

log = logging.getLogger("make_slim_repo")

_SPLIT_RE = re.compile(r"^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<n>\d{5})\.gguf$")


def select(files: dict[str, int], patterns: list[str]) -> list[str]:
    out = sorted(f for f in files if any(fnmatch.fnmatch(f, p) or fnmatch.fnmatch(os.path.basename(f), p) for p in patterns))
    # warn about incomplete split sets
    groups: dict[tuple[str, int], set[int]] = {}
    for f in out:
        m = _SPLIT_RE.match(f)
        if m:
            groups.setdefault((m.group("prefix"), int(m.group("n"))), set()).add(int(m.group("idx")))
    for (prefix, n), idx in groups.items():
        if len(idx) != n:
            raise SystemExit(f"split set {prefix} is incomplete: have {sorted(idx)} of {n}, fix --include")
    return out


def readme(src: str, sha: str, files: list[str], sizes: dict[str, int], license_id: str | None) -> str:
    total = sum(sizes[f] for f in files) / 2**30
    head = ["---"]
    if license_id:
        head.append(f"license: {license_id}")
    head += [f"base_model: {src}", "tags:", "- gguf", "- inkhaul", "---", ""]
    body = [
        f"# {src.split('/')[-1]} (slim copy for InkHaul on Runpod)",
        "",
        f"Files copied unchanged from [{src}](https://huggingface.co/{src}) at revision `{sha}`.",
        "This repo holds only the files of one deployment, so a Runpod cached model downloads nothing else.",
        "",
        "| File | GiB |",
        "|---|---|",
    ]
    body += [f"| `{f}` | {sizes[f] / 2**30:.2f} |" for f in files]
    body += ["", f"Total: {total:.2f} GiB.", ""]
    return "\n".join(head + body)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="source repo, org/name")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--include", action="append", required=True, help="glob, repeat for more")
    ap.add_argument("--dst", required=True, help="target repo, you/name")
    ap.add_argument("--private", action="store_true", help="create the target repo as private")
    ap.add_argument("--workdir", default="slim-work", help="download dir, needs space for the largest file")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info = api.model_info(args.src, revision=args.revision, files_metadata=True)
    sizes = {s.rfilename: s.size or 0 for s in info.siblings or []}
    files = select(sizes, args.include)
    if not files:
        log.error("no file in %s matches %s", args.src, args.include)
        return 1

    log.info("%s @ %s -> %s", args.src, info.sha, args.dst)
    for f in files:
        log.info("  %8.2f GiB  %s", sizes[f] / 2**30, f)
    log.info("  %8.2f GiB  total", sum(sizes[f] for f in files) / 2**30)
    if args.dry_run:
        return 0

    api.create_repo(args.dst, private=args.private, exist_ok=True)
    have = {}
    try:
        dst_info = api.model_info(args.dst, files_metadata=True)
        have = {s.rfilename: s.size for s in dst_info.siblings or []}
    except Exception:  # noqa: BLE001 - a new repo has no info yet
        pass

    work = Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)
    for f in files:
        if have.get(f) == sizes[f]:
            log.info("skip %s, already in %s", f, args.dst)
            continue
        log.info("download %s", f)
        local = hf_hub_download(args.src, f, revision=info.sha, local_dir=work)
        log.info("upload %s", f)
        api.upload_file(path_or_fileobj=local, path_in_repo=f, repo_id=args.dst,
                        commit_message=f"Add {f} from {args.src}@{info.sha[:12] if info.sha else args.revision}")
        Path(local).unlink()

    license_id = getattr(info.card_data, "license", None) if info.card_data else None
    api.upload_file(path_or_fileobj=readme(args.src, info.sha or args.revision, files, sizes, license_id).encode(),
                    path_in_repo="README.md", repo_id=args.dst, commit_message="Add README")
    log.info("done: https://huggingface.co/%s", args.dst)
    log.info("set the Runpod endpoint's Model field to %s", args.dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
