#!/usr/bin/env python
"""Content-addressed store of the code every run executed, so each result can be traced to its exact code.

A run's snapshot (<run_dir>/_work/runner_snapshot) is deleted with _work on success, and the runner code can
change between runs (it was not under version control while the benchmark ran). So run.py also puts every
snapshot file into the store, once per content:

    <code_store_root>/blobs/<sha256>                 file contents (read-only, deduplicated)
    <code_store_root>/snapshots/<snapshot_id>.json   {"files": {relpath: sha256}, ...}

snapshot_id = sha256 of the canonical JSON of {relpath: sha256}; job.json records it (runner_snapshot.sha256)
and the adapter gets it as RUNNER_SNAPSHOT_SHA256 (written to versions.json). The runner's own files
(run.py, monitor.py, manifest.py, ...) and the method file are stored as blobs too. A new version of the runner
code costs about 400 KB. Keep the store for the life of the project.

    python runner/code_store.py show <snapshot_id> [--store DIR]
    python runner/code_store.py restore <snapshot_id> <dest_dir> [--store DIR]   # the exact code a run executed
    python runner/code_store.py cat <sha256> [--store DIR]

Standard library only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

SCHEMA = "nbme-code-snapshot/1"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def snapshot_id(files_sha256: dict) -> str:
    """Identity of a set of files: sha256 of the canonical JSON {relpath: sha256}."""
    return hashlib.sha256(json.dumps(dict(sorted(files_sha256.items())), sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def put_blob(store, path, sha=None) -> str:
    """Copy one file into the store (once per content); returns its sha256."""
    store = Path(store)
    sha = sha or sha256_file(path)
    dst = store / "blobs" / sha
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{sha}.{os.getpid()}.tmp")
        shutil.copyfile(path, tmp)
        if sha256_file(tmp) != sha:            # the file changed while being copied
            tmp.unlink()
            raise RuntimeError(f"{path} changed while it was stored")
        os.chmod(tmp, 0o444)
        os.replace(tmp, dst)
    return sha


def put_snapshot(store, root, files_sha256: dict, note=None) -> dict:
    """Store every file of a snapshot dir ``root`` ({relpath: sha256} as computed from the copies) and its
    listing. Returns {"sha256": snapshot_id, "store": ..., "listing": path}."""
    store = Path(store)
    for rel, sha in files_sha256.items():
        put_blob(store, Path(root) / rel, sha)
    sid = snapshot_id(files_sha256)
    lst = store / "snapshots" / f"{sid}.json"
    if not lst.exists():
        lst.parent.mkdir(parents=True, exist_ok=True)
        tmp = lst.with_name(f".{sid}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"schema": SCHEMA, "snapshot_id": sid,
                                   "first_stored": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                                   "note": note, "files": dict(sorted(files_sha256.items()))}, indent=1) + "\n")
        os.replace(tmp, lst)
    return {"sha256": sid, "store": str(store), "listing": str(lst)}


def load_snapshot(store, sid) -> dict:
    return json.loads((Path(store) / "snapshots" / f"{sid}.json").read_text())


def restore(store, sid, dest) -> Path:
    dest = Path(dest)
    for rel, sha in load_snapshot(store, sid)["files"].items():
        p = dest / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(store) / "blobs" / sha, p)
        if sha256_file(p) != sha:
            raise RuntimeError(f"blob {sha} is corrupt")
    return dest


def default_store() -> Path:
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import run  # noqa: E402
        return Path(run.code_store_root(run.load_site()))
    except Exception:  # noqa: BLE001
        return Path(__file__).resolve().parents[1] / "derived" / "code_store"


def _main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--store", help="default: site.yaml paths.code_store_root")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show")
    s.add_argument("snapshot_id")
    r = sub.add_parser("restore")
    r.add_argument("snapshot_id")
    r.add_argument("dest")
    c = sub.add_parser("cat")
    c.add_argument("sha256")
    a = ap.parse_args(argv)
    store = Path(a.store) if a.store else default_store()
    if a.cmd == "show":
        print(json.dumps(load_snapshot(store, a.snapshot_id), indent=1))
    elif a.cmd == "restore":
        print(f"restored {a.snapshot_id} to {restore(store, a.snapshot_id, a.dest)}")
    else:
        sys.stdout.write((store / "blobs" / a.sha256).read_text())
    return 0


if __name__ == "__main__":
    sys.exit(_main())
