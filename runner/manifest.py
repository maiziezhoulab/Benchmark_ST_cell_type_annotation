#!/usr/bin/env python
"""md5 manifests of the standard input dirs: create and verify; check that an input dir holds no truth.

run.py verifies the manifest before every job and stops if a file changed after export (rc 3), or if the
input tree carries evaluation data or points at a labelled source dataset (rc 4).
Standard library only, so it can be imported from any env (runner, exporter, adapters).

Manifest layout (``<input_dir>/manifest.json``)::

    {
      "schema": "nbme-runner-inputs/1",
      "setting_id": "kidney_Hour4L",
      "created": "2026-09-26T16:00:00+00:00",
      "exporter": {"script": "runner/inputs/export_inputs.py", "sha256": "...", "git": null},
      "n": {"ref_cells": 0, "ref_genes": 0, "query_cells": 0, "query_genes": 0, "shared_genes": 0},
      "sources": [{"name": "source.h5ad", "md5": "...", "size": 0, "role": "query"}],
      "files": {
        "query.h5ad":             {"md5": "...", "size": 0},
        "mtx/query_counts.mtx.gz": {"md5": "...", "size": 0},
        "ref.h5ad": {"md5": "...", "size": 0, "path": "../_shared/refs/<ref_id>/ref.h5ad"}
      }
    }

* ``files`` keys are paths relative to the input dir (posix). An entry may carry
  ``path`` (absolute, or relative to the input dir) when the file lives elsewhere,
  e.g. a shared reference such as the pooled kidney reference, which many kidney settings
  use. ``resolve()`` follows it; symlinks work too.
* ``sources`` name the source files without their path (see truth_free_problems below).
* ``smoke/`` is a separate input dir with its own manifest.json and is not listed
  in the parent manifest (``build_manifest`` skips it).
* Any other top-level keys are kept as they are (free-form provenance).

CLI::

    python runner/manifest.py create <input_dir> [--setting-id ID]
    python runner/manifest.py verify <input_dir> [--level full|size]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import sys
from pathlib import Path

MANIFEST_NAME = "manifest.json"
SCHEMA = "nbme-runner-inputs/1"
_CHUNK = 16 * 1024 * 1024

# in-process cache: (realpath, size, mtime_ns) -> md5, so a job list hashes a shared file once
_MD5_CACHE: dict[tuple, str] = {}


class ManifestError(RuntimeError):
    """Input manifest missing, malformed, or not matching the files on disk. The run must stop."""


def md5_file(path, use_cache: bool = True) -> str:
    p = Path(path)
    st = p.stat()
    key = (str(p.resolve()), st.st_size, st.st_mtime_ns)
    if use_cache and key in _MD5_CACHE:
        return _MD5_CACHE[key]
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            h.update(block)
    out = h.hexdigest()
    _MD5_CACHE[key] = out
    return out


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def md5_bytes(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def file_entry(path, input_dir=None, point_to: bool = False) -> dict:
    """md5 + size of one file. ``point_to=True`` records where it lives (for shared files)."""
    p = Path(path)
    e = {"md5": md5_file(p), "size": p.stat().st_size}
    if point_to:
        if input_dir is not None:
            try:
                e["path"] = os.path.relpath(p.resolve(), Path(input_dir).resolve())
            except ValueError:
                e["path"] = str(p.resolve())
        else:
            e["path"] = str(p.resolve())
    return e


def build_manifest(input_dir, setting_id=None, n=None, sources=None, exporter=None,
                   external=None, exclude_dirs=("smoke",), extra=None) -> dict:
    """Hash every file under ``input_dir`` (except manifest.json and ``exclude_dirs``).

    external: {logical_name: path} for files the setting uses but does not copy
              (kidney pooled reference). Stored with a ``path`` pointer.
    sources:  list of source paths (hashed here) or of ready dicts {path, md5, size}.
    """
    d = Path(input_dir)
    files = {}
    for root, dirs, fnames in os.walk(d, followlinks=True):
        rel_root = Path(root).relative_to(d)
        if rel_root == Path("."):
            dirs[:] = [x for x in dirs if x not in exclude_dirs]
        dirs.sort()
        for fn in sorted(fnames):
            rel = (rel_root / fn).as_posix()
            if rel == MANIFEST_NAME or fn.startswith(".nfs"):
                continue
            p = Path(root) / fn
            files[rel] = file_entry(p, d, point_to=p.is_symlink())
    for name, path in (external or {}).items():
        files[name] = file_entry(path, d, point_to=True)
    src = []
    for s in sources or []:
        if isinstance(s, dict):
            src.append(s)
        else:
            src.append({"path": str(s), **file_entry(s)})
    man = {
        "schema": SCHEMA,
        "setting_id": setting_id if setting_id is not None else d.name,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "exporter": exporter or {},
        "n": n or {},
        "sources": src,
        "files": dict(sorted(files.items())),
    }
    if extra:
        man.update(extra)
    return man


def write_manifest(input_dir, manifest: dict) -> Path:
    p = Path(input_dir) / MANIFEST_NAME
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp, p)
    return p


def load_manifest(input_dir) -> dict:
    p = Path(input_dir) / MANIFEST_NAME
    if not p.is_file():
        raise ManifestError(f"no {MANIFEST_NAME} in {input_dir}")
    try:
        man = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        raise ManifestError(f"{p} is not valid JSON: {e}") from None
    man["files"] = _normalise_files(man.get("files"), p)
    return man


def _normalise_files(files, where) -> dict:
    """Accept the canonical dict form, or a list of {name|path, md5, size}."""
    if isinstance(files, dict):
        out = files
    elif isinstance(files, list):
        out = {}
        for e in files:
            name = e.get("name") or e.get("relpath") or e.get("path")
            if not name:
                raise ManifestError(f"{where}: file entry without name: {e}")
            out[name] = {k: v for k, v in e.items() if k not in ("name", "relpath")}
            if e.get("path") == name:
                out[name].pop("path", None)
    else:
        raise ManifestError(f"{where}: 'files' missing or not a dict/list")
    for name, e in out.items():
        if not isinstance(e, dict) or "md5" not in e:
            raise ManifestError(f"{where}: entry '{name}' has no md5")
    return out


def resolve(input_dir, name, manifest=None) -> Path:
    """Path of logical file ``name`` (e.g. 'ref.h5ad'): the file in the dir, else the manifest pointer."""
    d = Path(input_dir)
    p = d / name
    if p.exists():
        return p
    if manifest is None:
        try:
            manifest = load_manifest(d)
        except ManifestError:
            manifest = {"files": {}}
    e = manifest.get("files", {}).get(name)
    if e and e.get("path"):
        q = Path(e["path"])
        q = q if q.is_absolute() else (d / q)
        if q.exists():
            return q
        raise FileNotFoundError(f"{name}: manifest points to {q}, which does not exist")
    raise FileNotFoundError(f"{name} not found in {d} (and no pointer in its manifest)")


# ----------------------------------------------------------------------------- truth isolation
# The input tree an adapter receives must hold no evaluation data: no truth file (the truth lives under
# site.yaml paths.truth_root, see common/truth.py), no truth-derived manifest field, and nothing that locates the
# labelled source datasets (their obs hold the truth of the query cells): no source-file path, no source
# label/section column.
TRUTH_FILE_RE = re.compile(r"(truth|label_map)", re.I)
TRUTH_MANIFEST_KEYS = frozenset({
    "evaluation", "truth_type_counts", "query_truth_type_counts", "query_truth_types", "n_truth_types",
    "reference_absent", "truth_types_not_in_ref_vocabulary", "columns_predicting_truth", "truth_complete",
    "truth_source", "reported_outputs"})
# keys that locate a labelled source dataset or its label column (layout <= 2 manifests carried them)
SOURCE_LOCATOR_KEYS = frozenset({"label_col", "section_col", "dataset_roots_from"})
REF_MANIFEST_NAME = "ref_manifest.json"   # shared references (<inputs_root>/_shared/refs/<ref_id>/)


def _truth_keys(obj, path=""):
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            here = f"{path}.{k}" if path else str(k)
            if k in TRUTH_MANIFEST_KEYS:
                out.append(here)
            out += _truth_keys(v, here)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += _truth_keys(v, f"{path}[{i}]")
    return out


def _strings(obj, path=""):
    """(path, value) of every string in a JSON object."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _strings(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        yield path, obj


def source_locator_problems(man: dict, forbidden=()) -> list:
    """Why a manifest (input manifest.json or shared ref_manifest.json) locates a labelled source; [] if
    it does not: a `sources[*]` entry with a `path`, a key in SOURCE_LOCATOR_KEYS, a `settings_file.path`, or
    (with `forbidden`, e.g. the site's dataset paths) any string value that contains one of those strings."""
    probs = []
    body = {k: v for k, v in man.items() if k != "files"}
    srcs = body.get("sources")
    if isinstance(srcs, list):
        with_path = [i for i, e in enumerate(srcs) if isinstance(e, dict) and e.get("path")]
        if with_path:
            probs.append(f"sources[{with_path[0]}] (and {len(with_path) - 1} more) name the source file by path"
                         if len(with_path) > 1 else f"sources[{with_path[0]}] names the source file by path")
    locs = []

    def walk(o, path=""):
        if isinstance(o, dict):
            for k, v in o.items():
                here = f"{path}.{k}" if path else str(k)
                if k in SOURCE_LOCATOR_KEYS:
                    locs.append(here)
                walk(v, here)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]")
    walk(body)
    if locs:
        probs.append(f"source locator field(s): {', '.join(locs[:6])}")
    sf = body.get("settings_file")
    if isinstance(sf, dict) and sf.get("path"):
        probs.append("settings_file.path names the settings file (source recipe)")
    lits = [f for f in forbidden if f]
    if lits:
        hits = [f"{k}" for k, v in _strings(man) if any(f in v for f in lits)]
        if hits:
            probs.append(f"dataset path(s) in {', '.join(hits[:6])}")
    return probs


def _ref_manifest_of(target: Path, stop: Path):
    """The ref_manifest.json of the shared reference a linked file belongs to (target or up to 3 parents)."""
    for d in [target if target.is_dir() else target.parent, *list(target.parents)[:3]]:
        if stop is not None and d == stop:
            break
        m = d / REF_MANIFEST_NAME
        if m.is_file():
            return m
    return None


def truth_free_problems(input_dir, truth_root=None, forbidden=()) -> list:
    """Why the input dir (incl. smoke/) is NOT truth-free; [] if it is. Checks file names (anything named
    *truth* / *label_map*), manifest keys (TRUTH_MANIFEST_KEYS), that no file, symlink or manifest pointer
    resolves into ``truth_root``, and that no manifest (the input manifests and the ref_manifest.json of every
    shared reference a link or pointer leads to) locates a labelled source dataset (source_locator_problems;
    ``forbidden``: literal dataset paths that must not appear in any manifest string)."""
    d = Path(input_dir)
    probs = []
    troot = Path(truth_root).resolve() if truth_root else None
    inputs_root = d.resolve().parent if d.name != "smoke" else d.resolve().parent.parent
    # ref_manifest.json files of the shared references that a symlink or manifest pointer leads to -> first link
    ref_mans = {}

    def _inside_truth(p):
        if troot is None:
            return False
        try:
            Path(p).resolve().relative_to(troot)
            return True
        except (ValueError, OSError):
            return False

    def _note_link(rel, target):
        try:
            t = Path(target).resolve()
        except OSError:
            return
        rm = _ref_manifest_of(t, inputs_root.parent)
        if rm is not None:
            ref_mans.setdefault(rm, rel)

    if troot is not None and (_inside_truth(d) or str(troot).startswith(str(d.resolve()) + os.sep)):
        probs.append(f"input dir {d} and truth root {troot} overlap")
    for root, dirs, fnames in os.walk(d, followlinks=False):
        dirs.sort()
        for fn in sorted(fnames + [x for x in dirs if Path(root, x).is_symlink()]):
            p = Path(root) / fn
            rel = p.relative_to(d).as_posix()
            if TRUTH_FILE_RE.search(fn):
                probs.append(f"evaluation file in the input tree: {rel}")
            if p.is_symlink():
                if _inside_truth(p):
                    probs.append(f"{rel} links into the truth root")
                _note_link(rel, p)
            if fn in (MANIFEST_NAME, REF_MANIFEST_NAME):
                try:
                    man = json.loads(p.read_text())
                except (OSError, json.JSONDecodeError):
                    continue
                keys = _truth_keys({k: v for k, v in man.items() if k != "files"})
                if keys:
                    probs.append(f"{rel} carries truth-derived field(s): {', '.join(keys[:8])}")
                probs += [f"{rel}: {x}" for x in source_locator_problems(man, forbidden)]
                for name, e in (man.get("files") or {}).items() if isinstance(man.get("files"), dict) else []:
                    if TRUTH_FILE_RE.search(Path(name).name):
                        probs.append(f"{rel} lists evaluation file {name}")
                    if isinstance(e, dict) and e.get("path"):
                        q = Path(e["path"])
                        q = q if q.is_absolute() else p.parent / q
                        if _inside_truth(q):
                            probs.append(f"{rel}: '{name}' points into the truth root")
                        _note_link(f"{rel}:{name}", q)
    for rm, via in sorted(ref_mans.items()):
        try:
            man = json.loads(rm.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        where = f"shared reference manifest {rm.parent.name}/{REF_MANIFEST_NAME} (via {via})"
        keys = _truth_keys({k: v for k, v in man.items() if k not in ("files", "smoke_files")})
        if keys:
            probs.append(f"{where} carries truth-derived field(s): {', '.join(keys[:8])}")
        probs += [f"{where}: {x}" for x in source_locator_problems(
            {k: v for k, v in man.items() if k not in ("files", "smoke_files")}, forbidden)]
    return probs


def unlisted_files(input_dir, manifest=None) -> list:
    """Files in the input dir (not smoke/, not manifest.json) that its manifest does not list; run.py warns
    about them, since they are not verified."""
    d = Path(input_dir)
    man = manifest or load_manifest(d)
    listed = set(man["files"])
    out = []
    for root, dirs, fnames in os.walk(d, followlinks=True):
        rel_root = Path(root).relative_to(d)
        if rel_root == Path("."):
            dirs[:] = [x for x in dirs if x != "smoke"]
        for fn in fnames:
            rel = (rel_root / fn).as_posix()
            if rel != MANIFEST_NAME and not fn.startswith(".nfs") and rel not in listed:
                out.append(rel)
    return sorted(out)


def verify_manifest(input_dir, level: str = "full", required=()) -> dict:
    """Check every file listed in the manifest (existence, size, md5 when level='full').

    Raises ManifestError listing every problem. Returns a summary for job.json:
    {"input_dir", "manifest_md5", "level", "files": {name: md5}, "n": {...}}.
    """
    d = Path(input_dir)
    if level not in ("full", "size", "none"):
        raise ValueError(f"level must be full|size|none, not {level}")
    mpath = d / MANIFEST_NAME
    if not mpath.is_file():
        raise ManifestError(f"no {MANIFEST_NAME} in {d}: export the inputs first (runner/inputs/export_inputs.py)")
    man = load_manifest(d)
    problems = []
    for name in required:
        if name not in man["files"]:
            problems.append(f"required file '{name}' is not listed in the manifest")
    if level != "none":
        for name, e in man["files"].items():
            try:
                p = resolve(d, name, man)
            except FileNotFoundError as err:
                problems.append(f"{name}: missing ({err})")
                continue
            size = p.stat().st_size
            if "size" in e and int(e["size"]) != size:
                problems.append(f"{name}: size {size} != manifest {e['size']}")
                continue
            if level == "full":
                got = md5_file(p)
                if got != e["md5"]:
                    problems.append(f"{name}: md5 {got} != manifest {e['md5']}")
    if problems:
        msg = (f"input manifest verification FAILED for {d} ({len(problems)} problem(s)):\n  - "
               + "\n  - ".join(problems)
               + "\nThe inputs changed after export (or the export is incomplete). Re-export them; "
                 "do not edit manifest.json by hand.")
        raise ManifestError(msg)
    return {
        "input_dir": str(d.resolve()),
        "manifest_md5": md5_file(mpath, use_cache=False),
        "level": level,
        "setting_id": man.get("setting_id"),
        "files": {k: v["md5"] for k, v in man["files"].items()},
        "n": man.get("n", {}),
        "unlisted": unlisted_files(d, man),
    }


def _main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create", help="hash an input dir and write manifest.json")
    c.add_argument("input_dir")
    c.add_argument("--setting-id")
    v = sub.add_parser("verify", help="verify an input dir against its manifest.json")
    v.add_argument("input_dir")
    v.add_argument("--level", default="full", choices=["full", "size"])
    a = ap.parse_args(argv)
    if a.cmd == "create":
        p = write_manifest(a.input_dir, build_manifest(a.input_dir, setting_id=a.setting_id))
        print(f"wrote {p}")
        return 0
    try:
        s = verify_manifest(a.input_dir, level=a.level)
    except ManifestError as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 3
    print(f"OK: {len(s['files'])} files verified ({a.level}) in {s['input_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
