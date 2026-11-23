"""Clustering, gates and cluster statistics on top of an EmbeddingResult.

Clustering runs on the sampled events of an embedding (the same events that
are shown in the UMAP/t-SNE plot), either on the transformed marker values
(recommended — the same data the embedding was computed from) or on the 2-D
embedding coordinates.

Methods
-------
* FlowSOM-like: batch self-organising map (default 10x10 nodes) followed by
  hierarchical metaclustering (Ward) of the node codes into k metaclusters.
  The original FlowSOM (Van Gassen et al. 2015) uses an online SOM and
  ConsensusClusterPlus; results are similar but not identical.
* Leiden (PhenoGraph-like): k-nearest-neighbour graph, Jaccard-weighted
  edges (as PhenoGraph, Levine et al. 2015) and Leiden community detection
  (Traag et al. 2019) instead of Louvain. The number of clusters follows
  from the resolution.
* k-means (scikit-learn).

Cluster labels are renumbered by size: C1 is the largest cluster.

Gates are polygons in embedding coordinates; an event can lie in several
gates. Both clusters and gates are turned into "populations" (name + event
mask) for the heatmap and the frequency table.
"""
from __future__ import annotations

import time

import numpy as np

CL_FLOWSOM = "FlowSOM (SOM + Metacluster)"
CL_LEIDEN = "Leiden (PhenoGraph-ähnlich)"
CL_KMEANS = "k-Means"
CL_METHODS = [CL_FLOWSOM, CL_LEIDEN, CL_KMEANS]

CL_ON_MARKERS = "Markern (empfohlen)"
CL_ON_EMBEDDING = "2D-Einbettung"
CL_ON = [CL_ON_MARKERS, CL_ON_EMBEDDING]

CL_DEFAULTS = {"k": 10, "som_dim": 10, "n_neighbors": 30, "resolution": 1.0}

POP_GATES = "Gates (manuell)"


class ClusterCancelled(Exception):
    pass


# ---- algorithms -------------------------------------------------------------------
def _relabel_by_size(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    uniq, counts = np.unique(labels, return_counts=True)
    order = uniq[np.argsort(-counts, kind="stable")]
    lut = np.empty(int(uniq.max()) + 1, dtype=np.int32)
    lut[order] = np.arange(len(order), dtype=np.int32)
    return lut[labels]


def _bmu(X: np.ndarray, codes: np.ndarray, chunk: int = 50_000) -> np.ndarray:
    """Index of the nearest code vector for every row of X."""
    cc = (codes ** 2).sum(1)
    out = np.empty(len(X), dtype=np.int32)
    for s in range(0, len(X), chunk):
        d = cc[None, :] - 2.0 * X[s:s + chunk] @ codes.T
        out[s:s + chunk] = np.argmin(d, axis=1)
    return out


def som_batch(X: np.ndarray, xdim: int = 10, ydim: int = 10, rlen: int = 10, seed: int = 42,
              report=None) -> tuple[np.ndarray, np.ndarray]:
    """Batch SOM on a rectangular grid. Returns (codes, node of each event).
    The Gaussian neighbourhood shrinks geometrically from 2/3 of the grid
    diameter to 0.5 nodes, so the last epochs behave like k-means on the
    nodes."""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    nodes = xdim * ydim
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(xdim), np.arange(ydim), indexing="xy")
    grid = np.column_stack([gx.ravel(), gy.ravel()]).astype(float)
    gd = np.abs(grid[:, None, :] - grid[None, :, :]).max(axis=2)   # chebyshev ("maximum") as in FlowSOM
    codes = X[rng.choice(n, nodes, replace=n < nodes)].copy()
    r0 = max(float(np.quantile(gd, 0.67)), 1.0)
    r1 = 0.5
    for epoch in range(rlen):
        sigma = r0 * (r1 / r0) ** (epoch / max(rlen - 1, 1))
        if report:
            report(f"FlowSOM: SOM-Training Epoche {epoch + 1}/{rlen} ...")
        bmu = _bmu(X, codes)
        counts = np.bincount(bmu, minlength=nodes).astype(float)
        sums = np.zeros((nodes, X.shape[1]))
        np.add.at(sums, bmu, X)
        H = np.exp(-(gd ** 2) / (2.0 * sigma ** 2))
        num = H @ sums
        den = H @ counts
        ok = den > 1e-12
        codes[ok] = num[ok] / den[ok, None]
    return codes, _bmu(X, codes)


def flowsom(X: np.ndarray, k: int = 10, som_dim: int = 10, seed: int = 42, report=None
            ) -> tuple[np.ndarray, dict]:
    from scipy.cluster.hierarchy import fcluster, linkage

    codes, node = som_batch(X, som_dim, som_dim, seed=seed, report=report)
    used = np.unique(node)
    k = int(max(1, min(k, len(used))))
    if report:
        report(f"FlowSOM: Metaclustering der {len(used)} Knoten in {k} Cluster ...")
    if k == 1:
        meta = np.zeros(len(codes), dtype=np.int32)
    else:
        # only nodes that actually hold events take part in the metaclustering
        Z = linkage(codes[used], method="ward")
        meta = np.zeros(len(codes), dtype=np.int32)
        meta[used] = fcluster(Z, t=k, criterion="maxclust") - 1
    return meta[node], {"som_nodes": int(som_dim * som_dim), "nodes_used": int(len(used))}


def _knn(X: np.ndarray, k: int, seed: int) -> np.ndarray:
    """k nearest neighbours (without the point itself), rows sorted."""
    n = len(X)
    k = int(min(k, n - 1))
    # exact kd-tree search is faster up to ~100k events; pynndescent pays ~40 s numba compilation once
    if n <= 100_000:
        from sklearn.neighbors import NearestNeighbors

        idx = NearestNeighbors(n_neighbors=k + 1, n_jobs=-1).fit(X).kneighbors(X, return_distance=False)
    else:
        from pynndescent import NNDescent

        idx, _ = NNDescent(X, n_neighbors=k + 1, random_state=seed, n_jobs=-1).neighbor_graph
    rows = np.arange(n)[:, None]
    is_self = idx == rows
    # drop self (normally column 0); rows without self lose their farthest neighbour
    keep = ~is_self
    no_self = keep.all(axis=1)
    keep[no_self, -1] = False
    out = idx[keep].reshape(n, k)
    out.sort(axis=1)
    return out.astype(np.int64)


def _jaccard_weights(nbr: np.ndarray) -> np.ndarray:
    import numba

    @numba.njit(cache=False, nogil=True)
    def jac(nbr):
        n, k = nbr.shape
        w = np.zeros((n, k))
        for i in range(n):
            for jj in range(k):
                j = nbr[i, jj]
                a = 0
                b = 0
                c = 0
                while a < k and b < k:
                    if nbr[i, a] == nbr[j, b]:
                        c += 1
                        a += 1
                        b += 1
                    elif nbr[i, a] < nbr[j, b]:
                        a += 1
                    else:
                        b += 1
                w[i, jj] = c / (2.0 * k - c)
        return w

    return jac(nbr)


def leiden(X: np.ndarray, n_neighbors: int = 30, resolution: float = 1.0, seed: int = 42, report=None
           ) -> tuple[np.ndarray, dict]:
    import igraph as ig
    import leidenalg
    from scipy import sparse

    n = len(X)
    if report:
        report(f"Leiden: {n_neighbors} nächste Nachbarn für {n:,} Events ...")
    nbr = _knn(np.asarray(X, dtype=np.float32), n_neighbors, seed)
    if report:
        report("Leiden: Jaccard-Gewichte (gemeinsame Nachbarn) ...")
    w = _jaccard_weights(nbr)
    rows = np.repeat(np.arange(n), nbr.shape[1])
    W = sparse.csr_matrix((w.ravel(), (rows, nbr.ravel())), shape=(n, n))
    W = (W + W.T) * 0.5
    W = sparse.triu(W, k=1).tocoo()
    keep = W.data > 0
    g = ig.Graph(n=n, edges=np.column_stack([W.row[keep], W.col[keep]]).tolist(), directed=False)
    if report:
        report(f"Leiden: Community-Suche (Auflösung {resolution:g}, {g.ecount():,} Kanten) ...")
    part = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition, weights=W.data[keep].tolist(),
                                    resolution_parameter=float(resolution), seed=int(seed) & 0x7FFFFFFF,
                                    n_iterations=-1)
    return np.asarray(part.membership, dtype=np.int32), {"modularity": round(float(part.modularity), 4)}


def kmeans(X: np.ndarray, k: int = 10, seed: int = 42, report=None) -> tuple[np.ndarray, dict]:
    from sklearn.cluster import KMeans

    if report:
        report(f"k-Means: {k} Cluster ...")
    km = KMeans(n_clusters=int(min(k, len(X))), n_init=10, random_state=seed).fit(X)
    return km.labels_.astype(np.int32), {"inertia": float(km.inertia_)}


def run_clustering(X: np.ndarray, method: str, params: dict | None = None, seed: int = 42, report=None
                   ) -> tuple[np.ndarray, dict]:
    """Cluster labels 0..k-1 (0 = largest cluster) and an info dict."""
    p = dict(CL_DEFAULTS)
    p.update(params or {})
    X = np.ascontiguousarray(X, dtype=np.float64)
    finite = np.isfinite(X).all(axis=1)
    if not finite.all():
        X = np.where(np.isfinite(X), X, np.nanmedian(X, axis=0))
    if len(X) < 3:
        raise ValueError("Zu wenige Events zum Clustern.")
    t0 = time.time()
    if method == CL_FLOWSOM:
        labels, info = flowsom(X, k=int(p["k"]), som_dim=int(p["som_dim"]), seed=seed, report=report)
    elif method == CL_LEIDEN:
        labels, info = leiden(X, n_neighbors=int(p["n_neighbors"]), resolution=float(p["resolution"]), seed=seed,
                              report=report)
    elif method == CL_KMEANS:
        labels, info = kmeans(X, k=int(p["k"]), seed=seed, report=report)
    else:
        raise ValueError(f"Unbekannte Clustering-Methode {method!r}")
    labels = _relabel_by_size(labels)
    info["n_clusters"] = int(labels.max()) + 1
    info["seconds"] = round(time.time() - t0, 1)
    return labels, info


# ---- populations (clusters / gates) ------------------------------------------------
def gate_mask(coords: np.ndarray, vertices) -> np.ndarray:
    from matplotlib.path import Path

    return Path(np.asarray(vertices, dtype=float)).contains_points(np.asarray(coords, dtype=float))


def populations(res, source: str) -> list[tuple[str, np.ndarray]]:
    """[(name, event mask)] for a clustering name or POP_GATES."""
    if source == POP_GATES:
        return [(g["name"], gate_mask(res.coords, g["vertices"])) for g in res.gates]
    for cl in res.clusterings:
        if cl["name"] == source:
            labels = cl["labels"]
            return [(nm, labels == i) for i, nm in enumerate(cl["names"])]
    return []


def cluster_color(i: int) -> str:
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    pal = list(colormaps["tab20"].colors) + list(colormaps["tab20b"].colors) + list(colormaps["tab20c"].colors)
    return to_hex(pal[i % len(pal)])


# ---- transfer to all events (kNN classifier) -----------------------------------------
class KnnTransfer:
    """Assigns events that were not in the sample the labels of their k
    nearest sampled events (majority vote) in the same marker space the
    embedding/clustering used. Works for every method (t-SNE has no
    'transform' for new points; this does not need one)."""

    def __init__(self, ref_X: np.ndarray, k: int = 15):
        from sklearn.neighbors import NearestNeighbors

        self.ref_X = np.ascontiguousarray(ref_X, dtype=np.float32)
        self.k = int(max(1, min(k, len(self.ref_X) - 1)))
        self.nn = NearestNeighbors(n_neighbors=self.k, n_jobs=-1).fit(self.ref_X)

    def neighbors(self, X: np.ndarray, chunk: int = 200_000) -> np.ndarray:
        X = np.ascontiguousarray(X, dtype=np.float32)
        out = np.empty((len(X), self.k), dtype=np.int64)
        for s in range(0, len(X), chunk):
            out[s:s + chunk] = self.nn.kneighbors(X[s:s + chunk], return_distance=False)
        return out

    def self_neighbors(self) -> np.ndarray:
        """Neighbours of the reference events among the OTHER reference events
        (leave-one-out) — for an agreement check."""
        idx = self.nn.kneighbors(self.ref_X, n_neighbors=self.k + 1, return_distance=False)
        rows = np.arange(len(idx))[:, None]
        keep = idx != rows
        keep[keep.all(axis=1), -1] = False
        return idx[keep].reshape(len(idx), self.k)


def vote_labels(labels: np.ndarray, nbr: np.ndarray) -> np.ndarray:
    """Majority label among the neighbours (ties -> lower label = larger cluster)."""
    n_lab = int(labels.max()) + 1 if len(labels) else 1
    out = np.empty(len(nbr), dtype=np.int32)
    for s in range(0, len(nbr), 100_000):
        lab = labels[nbr[s:s + 100_000]]
        counts = np.zeros((len(lab), n_lab), dtype=np.int32)
        np.add.at(counts, (np.repeat(np.arange(len(lab)), lab.shape[1]), lab.ravel()), 1)
        out[s:s + 100_000] = counts.argmax(axis=1)
    return out


def vote_member(member: np.ndarray, nbr: np.ndarray) -> np.ndarray:
    """In a gate if at least half of the neighbours are."""
    return member.astype(np.float32)[nbr].mean(axis=1) >= 0.5


# ---- statistics --------------------------------------------------------------------
HM_SCALE_01 = "0–1 je Marker"
HM_SCALE_Z = "z-Score je Marker"
HM_SCALE_RAW = "Median (transformiert)"
HM_SCALES = [HM_SCALE_01, HM_SCALE_Z, HM_SCALE_RAW]


def median_matrix(values: np.ndarray, pops: list[tuple[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Median of every marker per population (rows) and the population sizes."""
    m = values.shape[1]
    M = np.full((len(pops), m), np.nan)
    sizes = np.zeros(len(pops), dtype=np.int64)
    for i, (_, mask) in enumerate(pops):
        sizes[i] = int(mask.sum())
        if sizes[i]:
            M[i] = np.nanmedian(values[mask], axis=0)
    return M, sizes


def scale_matrix(M: np.ndarray, mode: str) -> np.ndarray:
    if mode == HM_SCALE_RAW:
        return M
    if mode == HM_SCALE_Z:
        mu = np.nanmean(M, axis=0)
        sd = np.nanstd(M, axis=0)
        sd[~(sd > 0)] = 1.0
        return (M - mu) / sd
    lo = np.nanmin(M, axis=0)
    hi = np.nanmax(M, axis=0)
    span = hi - lo
    span[~(span > 0)] = 1.0
    return (M - lo) / span


def leaf_order(M: np.ndarray) -> np.ndarray:
    """Row order from average-linkage hierarchical clustering."""
    if len(M) < 3:
        return np.arange(len(M))
    from scipy.cluster.hierarchy import leaves_list, linkage

    X = np.nan_to_num(M, nan=np.nanmean(M) if np.isfinite(M).any() else 0.0)
    return leaves_list(linkage(X, method="average", optimal_ordering=True))


def frequency_table(res, pops: list[tuple[str, np.ndarray]]):
    """Per file: number of sampled events and % / count per population."""
    import pandas as pd

    n_files = len(res.files)
    total = np.bincount(res.file_idx, minlength=n_files)
    data = {"Datei": res.files, "Gruppe": res.groups, "Events (Stichprobe)": total}
    pct_cols = {}
    for name, mask in pops:
        cnt = np.bincount(res.file_idx[mask], minlength=n_files)
        data[f"{name} n"] = cnt
        pct_cols[f"{name} %"] = np.where(total > 0, 100.0 * cnt / np.maximum(total, 1), np.nan)
    data.update(pct_cols)
    return pd.DataFrame(data)
