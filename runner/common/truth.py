"""Where the query truth lives: the one helper that evaluation-side code uses to find it.

The truth is not part of the standard inputs. runner/inputs/export_inputs.py writes it to

    <paths.truth_root>/<setting_id>/query_truth.csv        cell_id,truth (same order as query.h5ad)
    <paths.truth_root>/<setting_id>/label_map.json         evaluation label map (snRNA settings only)
    <paths.truth_root>/<setting_id>/truth_manifest.json    md5s + the evaluation block (truth type counts,
                                                           reference-absent types and rule, harmonisation, ...)
    <paths.truth_root>/<setting_id>/smoke/...              the same for the smoke subset

paths.truth_root comes from runner/site.yaml (or $RUNNER_SITE). Adapters never see any of it: this file is
excluded from the per-run code snapshot, the runner drops RUNNER_SITE from the adapter's environment, and it
rejects adapter code that mentions the truth location.

    import importlib.util
    s = importlib.util.spec_from_file_location("runner_truth", "<repo>/runner/common/truth.py")
    T = importlib.util.module_from_spec(s); s.loader.exec_module(T)
    truth = pd.read_csv(T.truth_path("kidney_Hour4L"), dtype=str, keep_default_na=False).set_index("cell_id")["truth"]
    ev = T.truth_manifest("kidney_Hour4L")["evaluation"]           # harmonise_pred / reference_absent / ...

Needs only PyYAML (for site.yaml).
"""
from __future__ import annotations

import getpass
import json
import os
import re
from pathlib import Path

TRUTH_FILE = "query_truth.csv"
LABEL_MAP_FILE = "label_map.json"
TRUTH_MANIFEST = "truth_manifest.json"
RUNNER_ROOT = Path(__file__).resolve().parents[1]
_VAR = re.compile(r"\$\{([^}]+)\}")


def _site_file(site=None) -> Path:
    return Path(site or os.environ.get("RUNNER_SITE") or RUNNER_ROOT / "site.yaml")


def _resolve(value, ctx, depth=0):
    """Minimal ${a.b} / ${env:VAR} interpolation (the same syntax as run.py)."""
    if not isinstance(value, str) or depth > 20:
        return value

    def one(m):
        key = m.group(1)
        if key.startswith("env:"):
            v = os.environ.get(key[4:])
            if v is None:
                raise KeyError(f"environment variable {key[4:]} is not set")
            return v
        cur = ctx
        for part in key.split("."):
            if not isinstance(cur, dict) or part not in cur:
                raise KeyError(f"unknown placeholder ${{{key}}} in site.yaml")
            cur = cur[part]
        return str(_resolve(cur, ctx, depth + 1))
    new = _VAR.sub(one, value)
    return new if new == value else _resolve(new, ctx, depth + 1)


def truth_root(site=None) -> Path:
    """site.yaml paths.truth_root (absolute)."""
    import yaml
    p = _site_file(site)
    raw = yaml.safe_load(p.read_text()) or {}
    raw.setdefault("runner_root", str(RUNNER_ROOT))
    raw.setdefault("user", getpass.getuser())   # ${user}, as run.py load_site
    val = (raw.get("paths") or {}).get("truth_root")
    if not val:
        raise KeyError(f"{p}: paths.truth_root is not set (add e.g. 'truth_root: ${{nb_root}}/derived/truth' "
                       "under paths:)")
    return Path(os.path.abspath(_resolve(val, raw)))


def truth_dir(setting_id: str, smoke: bool = False, site=None) -> Path:
    d = truth_root(site) / setting_id
    return d / "smoke" if smoke else d


def truth_path(setting_id: str, smoke: bool = False, site=None) -> Path:
    """Path of query_truth.csv (cell_id,truth) for a setting (smoke=True: its smoke subset)."""
    p = truth_dir(setting_id, smoke, site) / TRUTH_FILE
    if not p.is_file():
        raise FileNotFoundError(f"{p} not found: export the setting (runner/inputs/export_inputs.py "
                                f"--setting {setting_id}) or check site.yaml paths.truth_root")
    return p


def truth_manifest(setting_id: str, smoke: bool = False, site=None) -> dict:
    """truth_manifest.json: files + md5s, the 'evaluation' block (truth type counts, reference-absent types,
    harmonisation), the truth-side checks and the source records."""
    return json.loads((truth_dir(setting_id, smoke, site) / TRUTH_MANIFEST).read_text())


def label_map_path(setting_id: str, smoke: bool = False, site=None):
    """label_map.json of the setting, or None if it has none."""
    p = truth_dir(setting_id, smoke, site) / LABEL_MAP_FILE
    return p if p.is_file() else None
