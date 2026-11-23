"""Dimensionality reduction (UMAP / opt-SNE / t-SNE / PCA) across many files.

Pipeline (GUI-independent; the tab in gui/dimred_tab.py drives it):

    per file: events of a population (pre-gate) -> random subsample
    (equal sizes per file or per group) -> selected channels -> transform
    (arcsinh / Logicle) -> optional z-score -> concatenate -> embed

Everything that influences the result (files, groups, population, sample
sizes, seed, channels, transform, method parameters) is stored together with
the coordinates in '<experiment>/embeddings/<name>.npz', so a result can be
reloaded and traced back later.

opt-SNE (Belkina et al. 2019, Nat Commun 10:5415) is implemented on top of
openTSNE: learning rate n/exaggeration, early exaggeration stopped when the
relative KL-divergence change per iteration peaks, the main phase stopped
once that change drops below 1/5000.
"""
from __future__ import annotations

import json
import os
import time
import zlib
from dataclasses import dataclass, field

import numpy as np

# ---- downsampling --------------------------------------------------------------
SAMPLE_PER_FILE_MIN = "Gleich viele pro Datei (kleinste Datei)"
SAMPLE_PER_FILE_N = "Gleich viele pro Datei (fest N)"
SAMPLE_PER_GROUP = "Gleich viele pro Gruppe"
SAMPLE_ALL = "Alle Events (kein Downsampling)"
SAMPLE_MODES = [SAMPLE_PER_FILE_MIN, SAMPLE_PER_FILE_N, SAMPLE_PER_GROUP, SAMPLE_ALL]


def _split_evenly(total: int, capacities: list[int]) -> list[int]:
    """Distribute `total` over bins as evenly as possible without exceeding
    any bin's capacity (water filling): a file with too few events gives its
    share to the others."""
    n = len(capacities)
    out = [0] * n
    remaining = min(total, sum(capacities))
    open_bins = [i for i in range(n) if capacities[i] > 0]
    while remaining > 0 and open_bins:
        share, extra = divmod(remaining, len(open_bins))
        still_open = []
        given = 0
        for k, i in enumerate(open_bins):
            want = share + (1 if k < extra else 0)
            take = min(want, capacities[i] - out[i])
            out[i] += take
            given += take
            if out[i] < capacities[i]:
                still_open.append(i)
        remaining -= given
        if given == 0:
            break
        open_bins = still_open
    return out


def plan_sample_sizes(counts: list[int], groups: list[str], mode: str, n: int | None = None
                      ) -> tuple[list[int], list[str]]:
    """Events to draw per file. Returns (sizes, warnings).

    * per file (minimum): every file contributes as many events as the
      smallest file has
    * per file (fixed N): N per file; smaller files contribute all they have
    * per group: every group contributes the same total (N, or the size of
      the smallest group), split evenly over the group's files
    * all: no downsampling
    """
    warnings: list[str] = []
    if not counts:
        return [], warnings
    if mode == SAMPLE_ALL:
        return list(counts), warnings
    if mode == SAMPLE_PER_FILE_MIN:
        m = min(counts)
        if m == 0:
            warnings.append("Mindestens eine Datei hat 0 Events in der Population — sie trägt nichts bei; "
                            "das Minimum wird über die übrigen Dateien bestimmt.")
            nonzero = [c for c in counts if c > 0]
            m = min(nonzero) if nonzero else 0
        return [min(c, m) for c in counts], warnings
    if mode == SAMPLE_PER_FILE_N:
        if not n or n <= 0:
            raise ValueError("Bitte eine Anzahl N > 0 angeben.")
        short = sum(1 for c in counts if c < n)
        if short:
            warnings.append(f"{short} Datei(en) haben weniger als {n} Events — sie tragen alle ihre Events bei, "
                            "die Stichproben sind dann nicht ganz gleich groß.")
        return [min(c, n) for c in counts], warnings
    if mode == SAMPLE_PER_GROUP:
        by_group: dict[str, list[int]] = {}
        for i, g in enumerate(groups):
            by_group.setdefault(g, []).append(i)
        totals = {g: sum(counts[i] for i in idx) for g, idx in by_group.items()}
        target = n if n and n > 0 else min(totals.values())
        short = [g for g, t in totals.items() if t < target]
        if short:
            warnings.append(f"Gruppe(n) mit weniger als {target} Events: {', '.join(short)} — sie tragen alle "
                            "ihre Events bei.")
        sizes = [0] * len(counts)
        for g, idx in by_group.items():
            for i, s in zip(idx, _split_evenly(target, [counts[i] for i in idx])):
                sizes[i] = s
        return sizes, warnings
    raise ValueError(f"Unbekannter Modus {mode!r}")


def draw_sample(candidate_idx: np.ndarray, size: int, seed: int, key: str) -> np.ndarray:
    """`size` random entries of `candidate_idx` (sorted). The generator is
    seeded with (seed, file key), so a file's sample does not change when
    other files are added or removed."""
    if size >= len(candidate_idx):
        return np.asarray(candidate_idx)
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, zlib.crc32(key.encode("utf-8"))])
    return np.sort(rng.choice(candidate_idx, size=size, replace=False))


# ---- transforms ----------------------------------------------------------------
TRANSFORM_ASINH = "arcsinh (Kofaktor)"
TRANSFORM_LOGICLE = "Logicle"
TRANSFORM_NONE = "Keine (linear)"
TRANSFORMS = [TRANSFORM_ASINH, TRANSFORM_LOGICLE, TRANSFORM_NONE]


def transform_values(values: np.ndarray, name: str, cofactor: float = 150.0, channel_range: float | None = None
                     ) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if name == TRANSFORM_ASINH:
        return np.arcsinh(values / max(float(cofactor), 1e-9))
    if name == TRANSFORM_LOGICLE:
        from flowkit._models.transforms import LogicleTransform

        t = float(channel_range) if channel_range else max(float(np.nanmax(np.abs(values))) if values.size else 1.0, 1.0)
        return np.asarray(LogicleTransform(param_t=t, param_w=0.5, param_m=4.5, param_a=0.0).apply(values), dtype=float)
    if name == TRANSFORM_NONE:
        return values
    raise ValueError(f"Unbekannte Transformation {name!r}")


def zscore(X: np.ndarray) -> np.ndarray:
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


# ---- embedding -------------------------------------------------------------------
METHOD_UMAP = "UMAP"
METHOD_OPTSNE = "opt-SNE"
METHOD_TSNE = "t-SNE (klassisch)"
METHOD_PCA = "PCA (schnell, linear)"
METHODS = [METHOD_UMAP, METHOD_OPTSNE, METHOD_TSNE, METHOD_PCA]

DEFAULT_PARAMS = {
    "n_neighbors": 15, "min_dist": 0.1,          # UMAP
    "perplexity": 30.0, "max_iter": 1000,        # t-SNE / opt-SNE
    "reproducible": True,                        # UMAP: seed -> deterministic, but single-threaded
}


class Cancelled(Exception):
    pass


def compute_embedding(X: np.ndarray, method: str, params: dict | None = None, seed: int = 42,
                      progress=None, cancel=None) -> tuple[np.ndarray, dict]:
    """2-D embedding of X (events x channels). Returns (coords, info).
    ``progress(text)`` may be called from this (worker) thread;
    ``cancel()`` returning True stops t-SNE/opt-SNE between iterations."""
    p = dict(DEFAULT_PARAMS)
    p.update(params or {})
    report = progress or (lambda _t: None)
    is_cancelled = cancel or (lambda: False)
    X = np.ascontiguousarray(X, dtype=np.float32)
    n = len(X)
    if n < 10:
        raise ValueError(f"Zu wenige Events für eine Einbettung ({n}).")
    info: dict = {}
    t0 = time.time()

    if method == METHOD_PCA:
        from sklearn.decomposition import PCA

        pca = PCA(n_components=2, random_state=seed)
        coords = pca.fit_transform(X)
        info["explained_variance"] = [float(v) for v in pca.explained_variance_ratio_]

    elif method == METHOD_UMAP:
        report("UMAP: lade Bibliothek (beim ersten Mal wird kompiliert, das kann ~1 min dauern) ...")
        import umap

        import inspect

        nn = int(min(max(2, int(p["n_neighbors"])), n - 1))
        kwargs = dict(
            n_components=2, n_neighbors=nn, min_dist=float(p["min_dist"]), metric="euclidean",
            random_state=int(seed) if p.get("reproducible", True) else None,
            n_jobs=1 if p.get("reproducible", True) else -1, low_memory=True, verbose=False,
        )
        if "compatibility_layout" in inspect.signature(umap.UMAP.__init__).parameters:
            kwargs["compatibility_layout"] = True  # umap-learn >= 0.6: keep the established 0.5.x layout
        reducer = umap.UMAP(**kwargs)
        report(f"UMAP: berechne {n:,} Events × {X.shape[1]} Kanäle (n_neighbors={nn}, min_dist={p['min_dist']}) ...")
        coords = reducer.fit_transform(X)

    elif method in (METHOD_OPTSNE, METHOD_TSNE):
        coords, tinfo = _run_tsne(X, opt=(method == METHOD_OPTSNE), perplexity=float(p["perplexity"]),
                                  max_iter=int(p["max_iter"]), seed=seed, report=report, is_cancelled=is_cancelled)
        info.update(tinfo)
    else:
        raise ValueError(f"Unbekannte Methode {method!r}")

    info["seconds"] = round(time.time() - t0, 1)
    return np.asarray(coords, dtype=np.float32), info


def _run_tsne(X, opt: bool, perplexity: float, max_iter: int, seed: int, report, is_cancelled):
    from openTSNE import TSNEEmbedding, affinity, initialization

    n = len(X)
    perplexity = float(min(perplexity, max(2.0, (n - 1) / 3.0)))
    name = "opt-SNE" if opt else "t-SNE"
    report(f"{name}: Nachbarschaften berechnen ({n:,} Events, Perplexity {perplexity:g}) ...")
    aff = affinity.PerplexityBasedNN(X, perplexity=perplexity, n_jobs=-1, random_state=seed)
    if is_cancelled():
        raise Cancelled()
    init = initialization.pca(X, random_state=seed)
    emb = TSNEEmbedding(init, aff, negative_gradient_method="fft", n_jobs=-1, random_state=seed)

    every = 10
    exaggeration = 12.0
    kl_hist: list[tuple[int, float]] = []
    state = {"phase": "EE", "offset": 0}

    def rel_change():
        (i0, k0), (i1, k1) = kl_hist[-2], kl_hist[-1]
        return (k0 - k1) / max(k0, 1e-12) / max(i1 - i0, 1)

    rc_hist: list[float] = []

    def callback(iteration, error, _embedding):
        if is_cancelled():
            return True
        it = state["offset"] + iteration
        kl_hist.append((it, float(error)))
        report(f"{name}: {'Early Exaggeration' if state['phase'] == 'EE' else 'Optimierung'} — "
               f"Iteration {it}, KL-Divergenz {error:.4f}")
        if not opt or len(kl_hist) < 2:
            return False
        rc = rel_change()
        if state["phase"] == "EE":
            rc_hist.append(rc)
            # stop early exaggeration once the relative KLD change has peaked
            return len(rc_hist) >= 3 and it >= 50 and rc_hist[-1] < rc_hist[-2] < rc_hist[-3]
        return it >= state["offset"] + 50 and 0 <= rc < 1.0 / 5000.0

    # early exaggeration: learning rate n / exaggeration (opt-SNE / openTSNE "auto")
    ee_iter = 500 if opt else 250
    emb = emb.optimize(n_iter=ee_iter, exaggeration=exaggeration, momentum=0.5, learning_rate="auto",
                       callbacks=callback, callbacks_every_iters=every)
    if is_cancelled():
        raise Cancelled()
    ee_done = kl_hist[-1][0] if kl_hist else ee_iter
    state["phase"], state["offset"] = "main", ee_done
    main_iter = max(max_iter - ee_done, 50) if opt else max(max_iter - ee_iter, 50)
    kl_hist.clear()
    emb = emb.optimize(n_iter=main_iter, exaggeration=1.0, momentum=0.8, learning_rate="auto",
                       callbacks=callback, callbacks_every_iters=every)
    if is_cancelled():
        raise Cancelled()
    total = kl_hist[-1][0] if kl_hist else ee_done + main_iter
    info = {"perplexity": perplexity, "early_exaggeration_iter": int(ee_done), "total_iter": int(total)}
    if kl_hist:
        info["kl_divergence"] = round(kl_hist[-1][1], 4)
    return np.asarray(emb), info


# ---- result container + persistence ----------------------------------------------
@dataclass
class EmbeddingResult:
    name: str
    method: str
    coords: np.ndarray            # (n, 2)
    file_idx: np.ndarray          # (n,) index into files
    event_idx: np.ndarray         # (n,) row of the event in its file
    files: list[str]              # relative paths
    groups: list[str]             # group per file
    channels: list[str]           # channels used as input
    labels: list[str]             # display labels (channel + marker)
    values: np.ndarray            # (n, n_channels) transformed input values (before z-score)
    params: dict = field(default_factory=dict)
    # [{"name", "method", "params", "info", "names": [cluster names], "labels": (n,) int array}]
    clusterings: list = field(default_factory=list)
    # [{"name", "vertices": [[x, y], ...]}]  polygons in embedding coordinates
    gates: list = field(default_factory=list)

    @property
    def n_events(self) -> int:
        return len(self.coords)

    def event_groups(self) -> np.ndarray:
        return np.asarray(self.groups, dtype=object)[self.file_idx]

    def to_frame(self):
        import pandas as pd

        df = pd.DataFrame({
            "Datei": np.asarray(self.files, dtype=object)[self.file_idx],
            "Gruppe": self.event_groups(),
            "Event": self.event_idx,
            f"{self.method_short}_1": self.coords[:, 0],
            f"{self.method_short}_2": self.coords[:, 1],
        })
        for j, lab in enumerate(self.labels):
            df[lab] = self.values[:, j]
        for cl in self.clusterings:
            df[f"Cluster: {cl['name']}"] = np.asarray(cl["names"], dtype=object)[cl["labels"]]
        if self.gates:
            from matplotlib.path import Path

            for g in self.gates:
                df[f"Gate: {g['name']}"] = Path(np.asarray(g["vertices"], float)).contains_points(
                    self.coords.astype(float)).astype(np.int8)
        return df

    @property
    def method_short(self) -> str:
        return {METHOD_UMAP: "UMAP", METHOD_OPTSNE: "optSNE", METHOD_TSNE: "tSNE", METHOD_PCA: "PC"}.get(
            self.method, "DIM")


EMBEDDINGS_DIR = "embeddings"


def safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_ " else "_" for c in name).strip() or "embedding"


def save_result(res: EmbeddingResult, directory: str) -> str:
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, safe_name(res.name) + ".npz")
    cl_meta = [{k: v for k, v in cl.items() if k != "labels"} for cl in res.clusterings]
    meta = {"name": res.name, "method": res.method, "files": res.files, "groups": res.groups,
            "channels": res.channels, "labels": res.labels, "params": res.params,
            "clusterings": cl_meta, "gates": res.gates}
    arrays = {f"cl_{i}": np.asarray(cl["labels"], dtype=np.int32) for i, cl in enumerate(res.clusterings)}
    # write to a temp file first so an interrupted save never destroys the existing result
    tmp = path + ".tmp.npz"
    np.savez_compressed(
        tmp, coords=res.coords.astype(np.float32), file_idx=res.file_idx.astype(np.int32),
        event_idx=res.event_idx.astype(np.int64), values=res.values.astype(np.float32),
        meta=np.array(json.dumps(meta, ensure_ascii=False)), **arrays,
    )
    os.replace(tmp, path)
    return path


def load_result(path: str) -> EmbeddingResult:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        clusterings = []
        for i, cl in enumerate(meta.get("clusterings", [])):
            key = f"cl_{i}"
            if key in z.files:
                clusterings.append(dict(cl, labels=z[key]))
        return EmbeddingResult(
            name=meta["name"], method=meta["method"], coords=z["coords"], file_idx=z["file_idx"],
            event_idx=z["event_idx"], files=meta["files"], groups=meta["groups"], channels=meta["channels"],
            labels=meta["labels"], values=z["values"], params=meta.get("params", {}),
            clusterings=clusterings, gates=list(meta.get("gates", [])),
        )


def list_results(directory: str) -> list[tuple[str, str]]:
    """(display name, path), newest first."""
    if not os.path.isdir(directory):
        return []
    out = []
    for f in os.listdir(directory):
        if f.lower().endswith(".npz") and not f.lower().endswith(".tmp.npz"):
            p = os.path.join(directory, f)
            out.append((os.path.getmtime(p), os.path.splitext(f)[0], p))
    out.sort(reverse=True)
    return [(name, p) for _, name, p in out]
