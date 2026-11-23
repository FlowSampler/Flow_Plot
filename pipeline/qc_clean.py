"""Automatic quality control of the acquisition over time ("flowAI-like").

A Python re-implementation of the IDEAS behind the R/Bioconductor packages
flowAI (Monaco et al. 2016, Bioinformatics 32:2473) and flowClean (Fletez-
Brant et al. 2016, Cytometry A 89:461). The results are NOT identical to the
R packages — the statistics are simpler and the defaults differ.

The events are split into consecutive time bins. Three checks (like flowAI)
plus one optional (like flowClean):

1. Flow rate:    events per bin; bins whose rate deviates strongly from the
                 typical rate (robust z-score on median/MAD) are bad
                 (clogs, bubbles, a sample running dry).
2. Signal:       per channel the median (arcsinh-transformed) per bin; a
                 change-point search (PELT, Gaussian mean change) splits the
                 run into stable segments. The longest segment is the
                 reference; segments whose level differs from it by more than
                 a minimum shift (fraction of the channel's spread) are bad.
3. Dynamic range: events at the upper end of the measuring range
                 (saturated, value >= 99.9 % of $PnR) in any checked channel.
4. Composition (optional, flowClean principle): each event gets a
                 phenotype code (above/below median in up to 6 fluorescence
                 channels); per bin the frequencies of the codes are
                 CLR-transformed and searched for change points like (2).

Result: one boolean "good" flag per event. The GUI stores it in
'<experiment>/qc/' and adds it to the data as channel "QC" (1 = good,
0 = removed), together with a gate-set "QC Good Events" (QC >= 0.5) for all
files, so the clean events can be used as the top gate everywhere.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

QC_DIR = "qc"
QC_CHANNEL = "QC"
QC_GATE_NAME = "QC Good Events"

_NON_FLUOR = re.compile(r"^(FSC|SSC|Time|TIME|Event|Width|Height)", re.IGNORECASE)


@dataclass
class QcSettings:
    check_rate: bool = True
    check_signal: bool = True
    check_range: bool = True
    check_composition: bool = False
    n_bins: int = 0                 # 0 = automatic (about 1000 events per bin, 20..500 bins)
    rate_z: float = 4.0             # robust z-score above which a bin's flow rate is anomalous
    penalty: float = 8.0            # change-point penalty (x log(n_bins)); larger = fewer change points
    min_shift: float = 0.25         # minimum level shift of a segment, in units of the channel's spread
    cofactor: float = 150.0         # arcsinh cofactor for the signal check
    channels: list[str] = field(default_factory=list)  # [] = all non-time channels

    @staticmethod
    def from_dict(d: dict) -> "QcSettings":
        s = QcSettings()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, v)
        return s


@dataclass
class QcResult:
    filename: str
    n_events: int
    good: np.ndarray                     # (n_events,) bool
    bad_rate: np.ndarray                 # per bin bool
    bad_signal: np.ndarray               # per bin bool
    bad_composition: np.ndarray          # per bin bool
    bad_range_events: int
    bin_edges: np.ndarray                # time edges (n_bins + 1)
    bin_counts: np.ndarray               # events per bin
    medians: dict[str, np.ndarray]       # channel -> per-bin median (transformed)
    segments: dict[str, list[tuple[int, int]]]  # channel -> change-point segments [(start, end) bins]
    time_channel: str
    settings: dict
    messages: list[str] = field(default_factory=list)

    @property
    def n_good(self) -> int:
        return int(self.good.sum())

    @property
    def pct_removed(self) -> float:
        return 100.0 * (1.0 - self.n_good / self.n_events) if self.n_events else 0.0

    def summary(self) -> dict:
        n_bins = len(self.bin_counts)
        return {
            "Datei": self.filename,
            "Events": self.n_events,
            "gut": self.n_good,
            "% entfernt": round(self.pct_removed, 2),
            "Bins Flussrate": int(self.bad_rate.sum()),
            "Bins Signal": int(self.bad_signal.sum()),
            "Bins Zusammensetzung": int(self.bad_composition.sum()),
            "Events Messbereich": int(self.bad_range_events),
            "Bins gesamt": n_bins,
        }


def find_time_channel(columns) -> str | None:
    cols = list(columns)
    for c in cols:
        if c.lower() == "time":
            return c
    return next((c for c in cols if "time" in c.lower()), None)


def default_qc_channels(columns) -> list[str]:
    """Every channel except time/event counters and derived/QC columns."""
    return [c for c in columns
            if not re.match(r"^(time|event)", c, re.IGNORECASE) and c != QC_CHANNEL]


# ---- change-point detection (PELT, Gaussian change in mean) -----------------------
def pelt_mean(y: np.ndarray, penalty: float, min_size: int = 3) -> list[int]:
    """Change points (indices where a new segment starts) of a 1-D series,
    PELT with a squared-error cost. ``y`` should be scaled to unit noise."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 2 * min_size:
        return []
    cs = np.concatenate([[0.0], np.cumsum(y)])
    cs2 = np.concatenate([[0.0], np.cumsum(y * y)])

    def cost(s, e):  # segment y[s:e], vectorized over s
        length = e - s
        seg = cs[e] - cs[s]
        return (cs2[e] - cs2[s]) - seg * seg / length

    F = np.full(n + 1, np.inf)
    F[0] = -penalty
    last = np.zeros(n + 1, dtype=int)
    candidates = np.array([0])
    for t in range(min_size, n + 1):
        cand = candidates[t - candidates >= min_size]
        if len(cand) == 0:
            candidates = np.append(candidates, t - min_size + 1) if t - min_size + 1 > 0 else candidates
            continue
        vals = F[cand] + cost(cand, t) + penalty
        k = int(np.argmin(vals))
        F[t] = vals[k]
        last[t] = cand[k]
        # pruning: keep candidates that could still be optimal
        keep = F[cand] + cost(cand, t) <= F[t]
        candidates = np.append(cand[keep], t - min_size + 1)
        candidates = candidates[candidates >= 0]
    cps = []
    t = n
    while t > 0:
        s = last[t]
        if s > 0:
            cps.append(s)
        t = s
    return sorted(cps)


def _robust_noise(y: np.ndarray) -> float:
    """Noise level of a slowly varying series from its first differences."""
    d = np.diff(y)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return 1.0
    mad = np.median(np.abs(d - np.median(d))) * 1.4826 / np.sqrt(2.0)
    if mad <= 0:
        mad = np.std(d) / np.sqrt(2.0)
    return float(mad) if mad > 0 else 1.0


def _segments_from_cps(cps: list[int], n: int) -> list[tuple[int, int]]:
    edges = [0, *cps, n]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1) if edges[i + 1] > edges[i]]


def _unstable_bins(series: np.ndarray, valid: np.ndarray, penalty: float, min_shift_abs: float
                   ) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Bins outside the reference (longest) segment whose level differs from
    it by more than ``min_shift_abs``. Bins with ``valid`` False are ignored
    for the search and never flagged here."""
    n = len(series)
    bad = np.zeros(n, dtype=bool)
    idx = np.flatnonzero(valid & np.isfinite(series))
    if len(idx) < 8:
        return bad, [(0, n)]
    y = series[idx]
    sigma = _robust_noise(y)
    cps = pelt_mean(y / sigma, penalty=penalty)
    segs = _segments_from_cps(cps, len(y))
    ref = max(segs, key=lambda s: s[1] - s[0])
    ref_level = float(np.median(y[ref[0]:ref[1]]))
    for s, e in segs:
        if (s, e) == ref:
            continue
        if abs(float(np.median(y[s:e])) - ref_level) > min_shift_abs:
            bad[idx[s:e]] = True
    # segments in original bin coordinates (for plotting)
    segs_bins = [(int(idx[s]), int(idx[e - 1]) + 1) for s, e in segs]
    return bad, segs_bins


# ---- main entry point ---------------------------------------------------------------
def run_qc(df: pd.DataFrame, filename: str, settings: QcSettings | None = None,
           channel_ranges: dict[str, float] | None = None) -> QcResult:
    s = settings or QcSettings()
    n = len(df)
    messages: list[str] = []
    tch = find_time_channel(df.columns)
    good = np.ones(n, dtype=bool)
    channels = [c for c in (s.channels or default_qc_channels(df.columns)) if c in df.columns]

    if tch is None or n < 100:
        messages.append("Kein Zeitkanal gefunden" if tch is None else f"Nur {n} Events")
        messages.append("Zeitabhängige Prüfungen übersprungen.")
        bin_edges = np.array([0.0, 1.0])
        bin_of_event = np.zeros(n, dtype=int)
        n_bins = 1
    else:
        t = df[tch].to_numpy(dtype=float)
        n_bins = int(s.n_bins) if s.n_bins and s.n_bins > 0 else int(np.clip(n // 1000, 20, 500))
        n_bins = max(min(n_bins, n // 20), 2)
        lo, hi = float(np.nanmin(t)), float(np.nanmax(t))
        if hi <= lo:
            hi = lo + 1.0
        bin_edges = np.linspace(lo, hi, n_bins + 1)
        bin_of_event = np.clip(np.searchsorted(bin_edges, t, side="right") - 1, 0, n_bins - 1)

    counts = np.bincount(bin_of_event, minlength=n_bins).astype(float)
    bad_rate = np.zeros(n_bins, dtype=bool)
    bad_signal = np.zeros(n_bins, dtype=bool)
    bad_comp = np.zeros(n_bins, dtype=bool)
    medians: dict[str, np.ndarray] = {}
    segments: dict[str, list[tuple[int, int]]] = {}
    time_ok = tch is not None and n >= 100 and n_bins >= 8

    # 1. flow rate
    if s.check_rate and time_ok:
        med = np.median(counts)
        mad = np.median(np.abs(counts - med)) * 1.4826
        # floor: Poisson noise and 10 % of the typical rate — with very even
        # bins the MAD is tiny and harmless wobbles would count as anomalies
        mad = max(mad, np.sqrt(med), 0.10 * med, 1.0)
        z = (counts - med) / mad
        bad_rate = np.abs(z) > float(s.rate_z)
        # the very last bin is usually partial (acquisition stopped mid-bin): only flag it when empty
        if n_bins > 1 and counts[-1] > 0:
            bad_rate[-1] = False

    valid_bins = ~bad_rate & (counts >= 5)

    # 2. signal acquisition
    if s.check_signal and time_ok:
        order = np.argsort(bin_of_event, kind="stable")
        sorted_bins = bin_of_event[order]
        starts = np.searchsorted(sorted_bins, np.arange(n_bins), side="left")
        ends = np.searchsorted(sorted_bins, np.arange(n_bins), side="right")
        pen = float(s.penalty) * np.log(max(n_bins, 3))
        for ch in channels:
            v = np.arcsinh(df[ch].to_numpy(dtype=float) / max(float(s.cofactor), 1e-9))
            vs = v[order]
            med_bins = np.array([np.median(vs[a:b]) if b - a >= 5 else np.nan for a, b in zip(starts, ends)])
            spread = np.subtract(*np.nanpercentile(v, [75, 25])) / 1.349
            if not np.isfinite(spread) or spread <= 0:
                spread = np.nanstd(v) or 1.0
            bad_ch, segs = _unstable_bins(med_bins, valid_bins, pen, float(s.min_shift) * spread)
            medians[ch] = med_bins
            segments[ch] = segs
            bad_signal |= bad_ch

    # 4. composition (flowClean principle)
    if s.check_composition and time_ok:
        fluor = [c for c in channels if not _NON_FLUOR.match(c)]
        if len(fluor) >= 1:
            vals = df[fluor].to_numpy(dtype=float)
            # up to 6 channels with the largest robust spread (2^6 = 64 phenotypes)
            spread = np.subtract(*np.nanpercentile(np.arcsinh(vals / s.cofactor), [90, 10], axis=0))
            use = np.argsort(spread)[::-1][:6]
            codes = np.zeros(n, dtype=int)
            for bit, j in enumerate(use):
                codes |= (vals[:, j] > np.nanmedian(vals[:, j])).astype(int) << bit
            n_codes = 1 << len(use)
            freq = np.zeros((n_bins, n_codes))
            np.add.at(freq, (bin_of_event, codes), 1.0)
            frac = (freq + 0.5) / (freq.sum(axis=1, keepdims=True) + 0.5 * n_codes)
            clr = np.log(frac) - np.log(frac).mean(axis=1, keepdims=True)
            overall = freq.sum(axis=0) / max(freq.sum(), 1.0)
            pen = float(s.penalty) * np.log(max(n_bins, 3))
            for k in np.flatnonzero(overall >= 0.02):  # only phenotypes with >= 2 % of the events
                col = clr[:, k]
                sd = np.nanstd(col[valid_bins]) if valid_bins.any() else 1.0
                bad_k, _ = _unstable_bins(col, valid_bins, pen, max(0.5 * sd, 0.15))
                bad_comp |= bad_k
        else:
            messages.append("Zusammensetzung: keine Fluoreszenzkanäle gewählt.")

    bad_bins = bad_rate | bad_signal | bad_comp
    good &= ~bad_bins[bin_of_event]

    # 3. dynamic range (saturated events)
    bad_range_events = 0
    if s.check_range:
        sat = np.zeros(n, dtype=bool)
        for ch in channels:
            r = (channel_ranges or {}).get(ch)
            if not r:
                continue
            sat |= df[ch].to_numpy(dtype=float) >= 0.999 * (float(r) - 1.0)
        bad_range_events = int(sat.sum())
        good &= ~sat

    return QcResult(
        filename=filename, n_events=n, good=good, bad_rate=bad_rate, bad_signal=bad_signal,
        bad_composition=bad_comp, bad_range_events=bad_range_events, bin_edges=bin_edges,
        bin_counts=counts, medians=medians, segments=segments, time_channel=tch or "",
        settings=asdict(s), messages=messages,
    )


# ---- persistence --------------------------------------------------------------------
def qc_file_path(qc_dir: str, rel_path: str) -> str:
    stem = rel_path.replace("\\", "/")
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in stem)
    return os.path.join(qc_dir, safe + ".npz")


def save_qc(res: QcResult, qc_dir: str, rel_path: str) -> str:
    os.makedirs(qc_dir, exist_ok=True)
    path = qc_file_path(qc_dir, rel_path)
    meta = {"filename": res.filename, "rel_path": rel_path, "n_events": res.n_events,
            "settings": res.settings, "summary": res.summary(), "messages": res.messages,
            "time_channel": res.time_channel,
            "segments": {k: [list(map(int, s)) for s in v] for k, v in res.segments.items()}}
    med_keys = list(res.medians)
    np.savez_compressed(
        path, good=np.packbits(res.good), bad_rate=res.bad_rate, bad_signal=res.bad_signal,
        bad_composition=res.bad_composition, bin_edges=res.bin_edges, bin_counts=res.bin_counts,
        medians=np.array([res.medians[k] for k in med_keys]) if med_keys else np.zeros((0, len(res.bin_counts))),
        meta=np.array(json.dumps({**meta, "median_channels": med_keys, "bad_range_events": res.bad_range_events},
                                 ensure_ascii=False)),
    )
    return path


def load_qc(qc_dir: str, rel_path: str) -> QcResult | None:
    path = qc_file_path(qc_dir, rel_path)
    if not os.path.isfile(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            n = int(meta["n_events"])
            med = z["medians"]
            return QcResult(
                filename=meta["filename"], n_events=n, good=np.unpackbits(z["good"])[:n].astype(bool),
                bad_rate=z["bad_rate"], bad_signal=z["bad_signal"], bad_composition=z["bad_composition"],
                bad_range_events=int(meta.get("bad_range_events", 0)), bin_edges=z["bin_edges"],
                bin_counts=z["bin_counts"],
                medians={k: med[i] for i, k in enumerate(meta.get("median_channels", []))},
                segments={k: [tuple(s) for s in v] for k, v in meta.get("segments", {}).items()},
                time_channel=meta.get("time_channel", ""), settings=meta.get("settings", {}),
                messages=meta.get("messages", []),
            )
    except (OSError, ValueError, KeyError):
        return None


def delete_qc(qc_dir: str, rel_path: str) -> None:
    path = qc_file_path(qc_dir, rel_path)
    if os.path.isfile(path):
        os.remove(path)
