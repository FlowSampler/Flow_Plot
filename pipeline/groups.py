"""Sample groups: which .fcs file belongs to which experimental group.

Stored per experiment in '<experiment>/groups.json':

    {"files": {"sub/a.fcs": "vehicle", "sub/b.fcs": "Wort"},
     "order": ["vehicle", "Wort"]}

Keys are paths relative to the experiment folder with '/' separators (same
convention as excluded_files.json). Files without an entry are "ohne Gruppe".

Groups can be proposed automatically (by subfolder, by filename with the
running number stripped, by a list of filename patterns, or by an FCS
keyword) and are then corrected by hand in the dialog.
"""
from __future__ import annotations

import json
import os
import re

from io_utils import natural_sort_key

GROUPS_FILE = "groups.json"
UNGROUPED = "(ohne Gruppe)"

AUTO_FOLDER = "Unterordner"
AUTO_NAME = "Dateiname ohne laufende Nummer"
AUTO_PATTERNS = "Dateiname enthält Muster (Liste)"
AUTO_KEYWORD = "FCS-Keyword"
AUTO_MODES = [AUTO_NAME, AUTO_FOLDER, AUTO_PATTERNS, AUTO_KEYWORD]


def rel_key(path: str, root: str) -> str:
    return os.path.relpath(path, root).replace(os.sep, "/")


def load_groups(experiment_dir: str) -> tuple[dict[str, str], list[str]]:
    """({relpath: group}, group order)."""
    try:
        with open(os.path.join(experiment_dir, GROUPS_FILE), "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        files = {str(k).replace("\\", "/"): str(v) for k, v in (raw.get("files") or {}).items() if str(v).strip()}
        order = [str(g) for g in (raw.get("order") or [])]
    except (OSError, ValueError, AttributeError, TypeError):
        return {}, []
    return files, normalize_order(order, files.values())


def save_groups(experiment_dir: str, files: dict[str, str], order: list[str]) -> None:
    path = os.path.join(experiment_dir, GROUPS_FILE)
    files = {k: v for k, v in files.items() if v and v != UNGROUPED}
    if not files:
        if os.path.isfile(path):
            os.remove(path)
        return
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"files": dict(sorted(files.items(), key=lambda kv: natural_sort_key(kv[0]))),
                   "order": normalize_order(order, files.values())}, fh, indent=2, ensure_ascii=False)


def normalize_order(order: list[str], groups) -> list[str]:
    """Keep the given order for groups still in use, append new ones sorted."""
    used = set(groups)
    out = [g for g in dict.fromkeys(order) if g in used]
    out += sorted(used - set(out), key=natural_sort_key)
    return out


# ---- automatic proposals -----------------------------------------------------
_TRAILING_RE = re.compile(r"[\s_\-.]*\d+$")
_LEADING_RE = re.compile(r"^(?:[A-Ha-h]\d{1,2}|\d+)(?=[\s_\-.]|$)[\s_\-.]*")
_SEP_RE = re.compile(r"^[\s_\-.]+|[\s_\-.]+$")
_RUNNING_NO_RE = re.compile(r"(?:^|_)(?:[A-Ha-h])?\d{1,3}\s+(\S.*)$")


def _common_prefix(names: list[str]) -> str:
    if len(names) < 2:
        return ""
    prefix = os.path.commonprefix(names)
    # only cut at a separator, so 'Sample1'/'Sample2' don't lose 'Sample'
    cut = max(prefix.rfind(c) for c in " _-.")
    return prefix[: cut + 1] if cut >= 0 else ""


def group_from_name(stem: str, prefix: str = "") -> str:
    """'I83-E95_04 vehicle lysate' (prefix 'I83-E95_') -> 'vehicle lysate'.
    Strips a common experiment prefix, a leading running number / well id
    (01, A1, B12) and a trailing number ('CD4_003' -> 'CD4')."""
    # '<anything>_NN <condition>' (running number after an underscore): take the condition
    m = _RUNNING_NO_RE.search(stem)
    if m:
        name = _TRAILING_RE.sub("", m.group(1))
        name = _SEP_RE.sub("", name)
        if name:
            return name
    name = stem[len(prefix):] if prefix and stem.startswith(prefix) else stem
    name = _LEADING_RE.sub("", name)
    name = _TRAILING_RE.sub("", name)
    name = _SEP_RE.sub("", name)
    return name or stem


def auto_groups(paths: list[str], root: str, mode: str, patterns: list[str] | None = None,
                keyword: str = "") -> dict[str, str]:
    """{relpath: group} proposal for the given files. Files without a match
    are left out (= ohne Gruppe)."""
    out: dict[str, str] = {}
    if mode == AUTO_FOLDER:
        for p in paths:
            rel = os.path.dirname(rel_key(p, root))
            out[rel_key(p, root)] = rel if rel else "(Hauptordner)"
    elif mode == AUTO_NAME:
        stems = [os.path.splitext(os.path.basename(p))[0] for p in paths]
        prefix = _common_prefix(stems)
        for p, stem in zip(paths, stems):
            out[rel_key(p, root)] = group_from_name(stem, prefix)
    elif mode == AUTO_PATTERNS:
        pats = sorted((s.strip() for s in (patterns or []) if s.strip()), key=len, reverse=True)
        for p in paths:
            name = os.path.basename(p).lower()
            # longest pattern first, so 'Wort lysate' beats 'Wort'
            hit = next((s for s in pats if s.lower() in name), None)
            if hit:
                out[rel_key(p, root)] = hit
    elif mode == AUTO_KEYWORD:
        from fcs_meta import read_keywords

        key = keyword.strip().upper()
        for p in paths:
            try:
                _, kw = read_keywords(p)
            except Exception:
                continue
            value = kw.get(key) or kw.get("$" + key.lstrip("$")) or kw.get(key.lstrip("$"))
            if value:
                out[rel_key(p, root)] = value.strip()
    else:
        raise ValueError(f"Unbekannter Modus {mode!r}")
    return out


def common_keywords(paths: list[str], limit: int = 8) -> list[str]:
    """Keywords present in the first few files whose values differ between
    files (= candidates for a grouping keyword), e.g. 'TUBE NAME', '$SRC'."""
    from fcs_meta import read_keywords

    values: dict[str, set[str]] = {}
    seen = 0
    for p in paths[:limit]:
        try:
            _, kw = read_keywords(p)
        except Exception:
            continue
        seen += 1
        for k, v in kw.items():
            if re.match(r"^\$?P\d+[A-Z]+$", k) or k.startswith(("$BEGIN", "$END", "$NEXT", "SPILL", "$SPILL")) \
                    or k in ("$BTIM", "$ETIM", "$TOT", "$DATE", "$LAST_MODIFIED", "EXPORT TIME", "$FIL", "GUID"):
                continue
            values.setdefault(k, set()).add(v)
    if seen < 2:
        return sorted(values)
    varying = [k for k, v in values.items() if len(v) > 1]
    preferred = ["TUBE NAME", "$SRC", "SAMPLE ID", "$SMNO", "GROUPNAME", "$CELLS", "EXPERIMENT NAME"]
    return sorted(set(varying) | {k for k in preferred if k in values},
                  key=lambda k: (k not in preferred, preferred.index(k) if k in preferred else 0, k))
