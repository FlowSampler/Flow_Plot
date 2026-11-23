"""Dimensionsreduktion tab: UMAP / opt-SNE / t-SNE over many files.

Files are picked group-wise in a tree, the events of a saved population
(pre-gate) are subsampled to equal sizes per file or per group, the chosen
channels are transformed and the embedding runs in a background thread so
the window stays responsive.
"""
from __future__ import annotations

import json
import math
import os
import queue
import threading
import time
import tkinter as tk
import traceback
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from dimred import (
    DEFAULT_PARAMS,
    EMBEDDINGS_DIR,
    METHOD_OPTSNE,
    METHOD_PCA,
    METHOD_TSNE,
    METHOD_UMAP,
    METHODS,
    SAMPLE_MODES,
    SAMPLE_PER_FILE_N,
    SAMPLE_PER_GROUP,
    TRANSFORM_ASINH,
    TRANSFORMS,
    Cancelled,
    EmbeddingResult,
    compute_embedding,
    draw_sample,
    list_results,
    load_result,
    plan_sample_sizes,
    safe_name,
    save_result,
    transform_values,
    zscore,
)
from clustering import cluster_color, gate_mask
from groups import UNGROUPED, rel_key
from gui.dimred_cluster import gate_color
from gui.dimred_transfer import LABEL_CHANNEL_PREFIX
from histogram_overlay import default_color
from qc_clean import QC_CHANNEL, QC_GATE_NAME
from gui.constants import GATE_SOURCE_NONE

DR_SETTINGS_FILE = "settings.json"
COLOR_GROUP = "Gruppe"
COLOR_FILE = "Datei"
COLOR_DENSITY = "Dichte"
COLOR_CLUSTER_PREFIX = "Cluster: "
COLOR_GATES = "Gates"
_CHECK, _UNCHECK, _PARTIAL = "☑", "☐", "◪"
_NON_FLUOR = ("FSC", "SSC", "Time", "TIME", "Event", "Width", "Height", QC_CHANNEL, LABEL_CHANNEL_PREFIX)
LARGE_N_WARNING = 300_000


class DimRedTabMixin:
    """Builds the Dimensionsreduktion tab and runs the embeddings."""

    # ---------------------------------------------------------------- UI
    def _build_dimred_tab(self, parent):
        self._dr_checked: set[str] = set()       # checked file paths
        self._dr_counts: dict[str, int] = {}     # path -> events in population (last count)
        self._dr_sizes: dict[str, int] = {}      # path -> drawn sample size (last run)
        self._dr_channels: list[str] = []
        self._dr_marker_names: dict[str, str] = {}
        self._dr_result: EmbeddingResult | None = None
        self._dr_thread: threading.Thread | None = None
        self._dr_queue: queue.Queue = queue.Queue()
        self._dr_cancel = threading.Event()
        self._dr_pending = None
        self._dr_results: list[tuple[str, str]] = []
        settings = self._dr_load_settings()

        pane = ttk.PanedWindow(parent, orient="horizontal")
        pane.pack(fill="both", expand=True)
        left = ttk.Frame(pane, width=440)
        pane.add(left, weight=0)
        right = ttk.Frame(pane)
        pane.add(right, weight=1)

        # ---- 1. files by group ----
        files = ttk.LabelFrame(left, text="1. Dateien (nach Gruppe) — Klick auf eine Zeile hakt an/ab")
        files.pack(fill="both", expand=True, padx=4, pady=(4, 2))
        tf = ttk.Frame(files)
        tf.pack(fill="both", expand=True, padx=2, pady=2)
        self.dr_tree = ttk.Treeview(tf, columns=("events", "sample"), show="tree headings", height=10,
                                    selectmode="browse")
        self.dr_tree.heading("#0", text="Gruppe / Datei")
        self.dr_tree.heading("events", text="Events (Pop.)")
        self.dr_tree.heading("sample", text="Stichprobe")
        self.dr_tree.column("#0", width=250)
        self.dr_tree.column("events", width=85, anchor="e", stretch=False)
        self.dr_tree.column("sample", width=75, anchor="e", stretch=False)
        vsb = ttk.Scrollbar(tf, orient="vertical", command=self.dr_tree.yview)
        self.dr_tree.configure(yscrollcommand=vsb.set)
        self.dr_tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="left", fill="y")
        self.dr_tree.bind("<ButtonRelease-1>", self._dr_on_tree_click)
        self.dr_tree.bind("<space>", lambda e: self._dr_toggle(self.dr_tree.focus()))
        fb = ttk.Frame(files)
        fb.pack(fill="x", padx=2, pady=(0, 2))
        ttk.Button(fb, text="Gruppen zuordnen...", command=self._open_groups_dialog).pack(side="left")
        ttk.Button(fb, text="Alle", width=5, command=lambda: self._dr_check_all(True)).pack(side="left", padx=(6, 0))
        ttk.Button(fb, text="Keine", width=6, command=lambda: self._dr_check_all(False)).pack(side="left", padx=2)
        ttk.Button(fb, text="Events zählen", command=self._dr_count_events).pack(side="left", padx=(6, 0))

        # ---- 2. population + sampling ----
        samp = ttk.LabelFrame(left, text="2. Population (Vorgate) & Stichprobe")
        samp.pack(fill="x", padx=4, pady=2)
        ttk.Label(samp, text="Population:").grid(row=0, column=0, sticky="w", padx=4)
        self.dr_pop_var = tk.StringVar(value=settings.get("population", GATE_SOURCE_NONE))
        self.dr_pop_combo = ttk.Combobox(samp, textvariable=self.dr_pop_var, state="readonly", width=30)
        self.dr_pop_combo.grid(row=0, column=1, columnspan=3, sticky="w", padx=4, pady=2)
        self.dr_pop_combo.bind("<<ComboboxSelected>>", lambda e: self._dr_counts_stale())
        self.dr_qc_var = tk.BooleanVar(value=settings.get("qc_only", False))
        ttk.Checkbutton(samp, text="zusätzlich nur QC-gute Events (Tab 'QC')", variable=self.dr_qc_var,
                        command=self._dr_counts_stale).grid(row=1, column=0, columnspan=4, sticky="w", padx=4)
        ttk.Label(samp, text="Stichprobe:").grid(row=2, column=0, sticky="w", padx=4)
        self.dr_mode_var = tk.StringVar(value=settings.get("mode", SAMPLE_MODES[0]))
        mode_combo = ttk.Combobox(samp, textvariable=self.dr_mode_var, values=SAMPLE_MODES, state="readonly",
                                  width=36)
        mode_combo.grid(row=2, column=1, columnspan=3, sticky="w", padx=4, pady=2)
        mode_combo.bind("<<ComboboxSelected>>", lambda e: self._dr_update_plan())
        ttk.Label(samp, text="N:").grid(row=3, column=0, sticky="w", padx=4)
        ttk.Label(samp, text="(fest N: pro Datei; pro Gruppe: Summe je Gruppe, leer = kleinste Gruppe)",
                  foreground="#777", wraplength=410).grid(row=5, column=0, columnspan=4, sticky="w", padx=4)
        self.dr_n_var = tk.StringVar(value=str(settings.get("n", "5000")))
        n_entry = ttk.Entry(samp, textvariable=self.dr_n_var, width=9)
        n_entry.grid(row=3, column=1, sticky="w", padx=4)
        n_entry.bind("<KeyRelease>", lambda e: self._dr_update_plan())
        ttk.Label(samp, text="Seed:").grid(row=3, column=2, sticky="e", padx=4)
        self.dr_seed_var = tk.StringVar(value=str(settings.get("seed", 42)))
        ttk.Entry(samp, textvariable=self.dr_seed_var, width=7).grid(row=3, column=3, sticky="w", padx=4)
        self.dr_plan_var = tk.StringVar(value="")
        ttk.Label(samp, textvariable=self.dr_plan_var, foreground="#555", wraplength=410, justify="left").grid(
            row=4, column=0, columnspan=4, sticky="w", padx=4, pady=(0, 2))

        # ---- 3. channels ----
        chf = ttk.LabelFrame(left, text="3. Kanäle (Strg/Shift für mehrere)")
        chf.pack(fill="x", padx=4, pady=2)
        lbf = ttk.Frame(chf)
        lbf.pack(fill="x", padx=2, pady=2)
        self.dr_channel_lb = tk.Listbox(lbf, selectmode="extended", exportselection=False, height=7)
        csb = ttk.Scrollbar(lbf, orient="vertical", command=self.dr_channel_lb.yview)
        self.dr_channel_lb.configure(yscrollcommand=csb.set)
        self.dr_channel_lb.pack(side="left", fill="x", expand=True)
        csb.pack(side="left", fill="y")
        self._dr_saved_channels = list(settings.get("channels", []))
        cb = ttk.Frame(chf)
        cb.pack(fill="x", padx=2)
        ttk.Button(cb, text="Fluoreszenz", command=self._dr_select_fluor).pack(side="left")
        ttk.Button(cb, text="Alle", width=5, command=lambda: self.dr_channel_lb.selection_set(0, "end")).pack(
            side="left", padx=2)
        ttk.Button(cb, text="Keine", width=6, command=lambda: self.dr_channel_lb.selection_clear(0, "end")).pack(
            side="left")
        tr = ttk.Frame(chf)
        tr.pack(fill="x", padx=2, pady=2)
        ttk.Label(tr, text="Transformation:").pack(side="left")
        self.dr_transform_var = tk.StringVar(value=settings.get("transform", TRANSFORM_ASINH))
        ttk.Combobox(tr, textvariable=self.dr_transform_var, values=TRANSFORMS, state="readonly", width=17).pack(
            side="left", padx=4)
        ttk.Label(tr, text="Kofaktor:").pack(side="left")
        self.dr_cof_var = tk.StringVar(value=str(settings.get("cofactor", 150)))
        ttk.Entry(tr, textvariable=self.dr_cof_var, width=6).pack(side="left", padx=4)
        self.dr_z_var = tk.BooleanVar(value=settings.get("zscore", False))
        ttk.Checkbutton(tr, text="z-Score", variable=self.dr_z_var).pack(side="left")

        # ---- 4. method ----
        mf = ttk.LabelFrame(left, text="4. Methode")
        mf.pack(fill="x", padx=4, pady=2)
        self.dr_method_var = tk.StringVar(value=settings.get("method", METHOD_UMAP))
        mcombo = ttk.Combobox(mf, textvariable=self.dr_method_var, values=METHODS, state="readonly", width=20)
        mcombo.grid(row=0, column=0, columnspan=2, sticky="w", padx=4, pady=2)
        mcombo.bind("<<ComboboxSelected>>", lambda e: self._dr_update_method())
        p = dict(DEFAULT_PARAMS)
        p.update(settings.get("params", {}))
        self.dr_nn_var = tk.StringVar(value=str(p["n_neighbors"]))
        self.dr_md_var = tk.StringVar(value=str(p["min_dist"]))
        self.dr_perp_var = tk.StringVar(value=f"{p['perplexity']:g}")
        self.dr_iter_var = tk.StringVar(value=str(p["max_iter"]))
        self.dr_repro_var = tk.BooleanVar(value=bool(p["reproducible"]))
        self._dr_umap_w = [
            ttk.Label(mf, text="n_neighbors:"), ttk.Entry(mf, textvariable=self.dr_nn_var, width=6),
            ttk.Label(mf, text="min_dist:"), ttk.Entry(mf, textvariable=self.dr_md_var, width=6),
            ttk.Checkbutton(mf, text="reproduzierbar (Seed, 1 Kern — langsamer)", variable=self.dr_repro_var),
        ]
        self._dr_tsne_w = [
            ttk.Label(mf, text="Perplexity:"), ttk.Entry(mf, textvariable=self.dr_perp_var, width=6),
            ttk.Label(mf, text="max. Iterationen:"), ttk.Entry(mf, textvariable=self.dr_iter_var, width=6),
        ]
        for i, w in enumerate(self._dr_umap_w[:4]):
            w.grid(row=1, column=i, sticky="w", padx=4)
        self._dr_umap_w[4].grid(row=2, column=0, columnspan=4, sticky="w", padx=4)
        for i, w in enumerate(self._dr_tsne_w):
            w.grid(row=1, column=i, sticky="w", padx=4)
        self.dr_method_hint = ttk.Label(mf, foreground="#555", wraplength=410, justify="left")
        self.dr_method_hint.grid(row=3, column=0, columnspan=4, sticky="w", padx=4)
        ttk.Label(mf, text="Name:").grid(row=4, column=0, sticky="w", padx=4, pady=(4, 0))
        self.dr_name_var = tk.StringVar(value="")
        ttk.Entry(mf, textvariable=self.dr_name_var, width=30).grid(row=4, column=1, columnspan=3, sticky="w",
                                                                   padx=4, pady=(4, 0))
        rb = ttk.Frame(mf)
        rb.grid(row=5, column=0, columnspan=4, sticky="we", padx=4, pady=4)
        self.dr_run_btn = ttk.Button(rb, text="Berechnen", command=self._dr_compute)
        self.dr_run_btn.pack(side="left")
        self.dr_cancel_btn = ttk.Button(rb, text="Abbrechen", command=self._dr_request_cancel, state="disabled")
        self.dr_cancel_btn.pack(side="left", padx=4)
        self.dr_progress = ttk.Progressbar(rb, mode="indeterminate", length=150)
        self.dr_progress.pack(side="left", padx=4, fill="x", expand=True)
        self.dr_status_var = tk.StringVar(value="")
        ttk.Label(left, textvariable=self.dr_status_var, foreground="#555", wraplength=430, justify="left").pack(
            anchor="w", padx=6, pady=(0, 4))

        # ---- right: result + plot ----
        bar = ttk.Frame(right)
        bar.pack(fill="x", padx=4, pady=(4, 0))
        ttk.Label(bar, text="Ergebnis:").pack(side="left")
        self.dr_result_var = tk.StringVar()
        self.dr_result_combo = ttk.Combobox(bar, textvariable=self.dr_result_var, state="readonly", width=34)
        self.dr_result_combo.pack(side="left", padx=4)
        self.dr_result_combo.bind("<<ComboboxSelected>>", lambda e: self._dr_load_selected())
        ttk.Button(bar, text="Löschen...", command=self._dr_delete_selected).pack(side="left")
        ttk.Button(bar, text="Daten exportieren (CSV)...", command=self._dr_export_csv).pack(side="right")
        self._build_dr_cluster_bars(right)
        self.dr_view_nb = ttk.Notebook(right)
        self.dr_view_nb.pack(fill="both", expand=True, padx=4, pady=(2, 4))
        emb_tab = ttk.Frame(self.dr_view_nb)
        self.dr_view_nb.add(emb_tab, text="Einbettung")
        bar2 = ttk.Frame(emb_tab)
        bar2.pack(fill="x", padx=4, pady=2)
        ttk.Label(bar2, text="Färben nach:").pack(side="left")
        self.dr_color_var = tk.StringVar(value=COLOR_GROUP)
        self.dr_color_combo = ttk.Combobox(bar2, textvariable=self.dr_color_var, state="readonly", width=22)
        self.dr_color_combo.pack(side="left", padx=4)
        self.dr_color_combo.bind("<<ComboboxSelected>>", lambda e: self._dr_draw())
        self.dr_split_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar2, text="ein Panel pro Gruppe", variable=self.dr_split_var, command=self._dr_draw).pack(
            side="left", padx=6)
        ttk.Label(bar2, text="Punktgröße:").pack(side="left")
        self.dr_size_var = tk.StringVar(value="auto")
        ps = ttk.Combobox(bar2, textvariable=self.dr_size_var, values=["auto", "0.5", "1", "2", "4", "8"], width=5)
        ps.pack(side="left", padx=4)
        ps.bind("<<ComboboxSelected>>", lambda e: self._dr_draw())
        ps.bind("<Return>", lambda e: self._dr_draw())
        self.dr_figure = Figure(figsize=(7, 6))
        self.dr_canvas = FigureCanvasTkAgg(self.dr_figure, master=emb_tab)
        self.dr_toolbar = NavigationToolbar2Tk(self.dr_canvas, emb_tab, pack_toolbar=True)
        self.dr_toolbar.update()
        # export buttons live in the toolbar row (the option row above is full)
        ttk.Button(self.dr_toolbar, text="Kopieren", command=lambda: self._copy_to_clipboard(
            self.dr_figure, self.dr_status_var)).pack(side="right", padx=2)
        ttk.Button(self.dr_toolbar, text="Plot exportieren...", command=lambda: self._open_plot_export(
            self.dr_figure, self.dr_canvas, suffix="embedding", status_var=self.dr_status_var)).pack(
            side="right", padx=2)
        self.dr_canvas.get_tk_widget().pack(fill="both", expand=True)
        self._dr_main_ax = None
        self._build_dr_heatmap_tab(self.dr_view_nb)
        self._build_dr_freq_tab(self.dr_view_nb)

        self._dr_update_method()
        self._refresh_dimred_files()
        self._dr_refresh_results()

    # ---------------------------------------------------------------- settings
    def _dr_dir(self) -> str:
        return os.path.join(self.input_dir, EMBEDDINGS_DIR)

    def _dr_load_settings(self) -> dict:
        try:
            with open(os.path.join(self._dr_dir(), DR_SETTINGS_FILE), "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError, TypeError):
            return {}

    def _dr_save_settings(self, d: dict):
        try:
            os.makedirs(self._dr_dir(), exist_ok=True)
            with open(os.path.join(self._dr_dir(), DR_SETTINGS_FILE), "w", encoding="utf-8") as fh:
                json.dump(d, fh, indent=2, ensure_ascii=False)
        except OSError:
            pass

    def _dr_on_experiment_loaded(self):
        """New experiment folder: forget file state, reload saved settings/results."""
        if not hasattr(self, "dr_tree"):
            return
        self._dr_checked = set()
        self._dr_counts.clear()
        self._dr_sizes.clear()
        self._dr_gate_stop()
        self._dr_result = None
        self._dr_reset_transfers()
        s = self._dr_load_settings()
        self._dr_saved_channels = list(s.get("channels", []))
        self._dr_channels = []
        self._refresh_dimred_files()
        self._dr_refresh_results()
        self._dr_after_result_change()

    # ---------------------------------------------------------------- file tree
    def _refresh_dimred_files(self):
        if not hasattr(self, "dr_tree"):
            return
        paths = list(self.fcs_paths)
        if not self._dr_checked and paths:
            self._dr_checked = set(paths)
        self._dr_checked &= set(paths)
        open_state = {iid: self.dr_tree.item(iid, "open") for iid in self.dr_tree.get_children()}
        self.dr_tree.delete(*self.dr_tree.get_children())
        self._dr_group_nodes: dict[str, str] = {}
        for g in self._groups_in_order(paths):
            gid = f"g::{g}"
            self._dr_group_nodes[g] = gid
            self.dr_tree.insert("", "end", iid=gid, text=g, open=open_state.get(gid, True))
        for i, p in enumerate(paths):
            g = self._group_of(p)
            self.dr_tree.insert(self._dr_group_nodes[g], "end", iid=f"f::{i}", text=os.path.relpath(p, self.input_dir))
        self._dr_update_tree_marks()

    def _dr_update_tree_marks(self):
        paths = self.fcs_paths
        for g, gid in getattr(self, "_dr_group_nodes", {}).items():
            kids = self.dr_tree.get_children(gid)
            members = [paths[int(k[3:])] for k in kids]
            n_checked = sum(1 for p in members if p in self._dr_checked)
            mark = _CHECK if n_checked == len(members) and members else (_PARTIAL if n_checked else _UNCHECK)
            ev = [self._dr_counts.get(p) for p in members if p in self._dr_checked]
            sm = [self._dr_sizes.get(p) for p in members if p in self._dr_checked]
            self.dr_tree.item(gid, text=f"{mark} {g}   ({n_checked}/{len(members)})", values=(
                f"{sum(ev):,}" if ev and None not in ev else "",
                f"{sum(sm):,}" if sm and None not in sm else ""))
            for k in kids:
                p = paths[int(k[3:])]
                mark = _CHECK if p in self._dr_checked else _UNCHECK
                n = self._dr_counts.get(p)
                s = self._dr_sizes.get(p) if p in self._dr_checked else None
                self.dr_tree.item(k, text=f"{mark} {os.path.relpath(p, self.input_dir)}", values=(
                    "" if n is None else f"{n:,}", "" if s is None else f"{s:,}"))
        self._dr_update_plan()

    def _dr_on_tree_click(self, event):
        if self.dr_tree.identify_region(event.x, event.y) not in ("tree", "cell"):
            return
        # clicks on the expand/collapse triangle only open/close the group
        if self.dr_tree.identify_element(event.x, event.y).endswith("indicator"):
            return
        iid = self.dr_tree.identify_row(event.y)
        if iid:
            self._dr_toggle(iid)

    def _dr_toggle(self, iid: str):
        if not iid:
            return
        if iid.startswith("g::"):
            members = [self.fcs_paths[int(k[3:])] for k in self.dr_tree.get_children(iid)]
            if all(p in self._dr_checked for p in members):
                self._dr_checked -= set(members)
            else:
                self._dr_checked |= set(members)
        else:
            p = self.fcs_paths[int(iid[3:])]
            self._dr_checked ^= {p}
        self._dr_update_tree_marks()

    def _dr_check_all(self, on: bool):
        self._dr_checked = set(self.fcs_paths) if on else set()
        self._dr_update_tree_marks()

    def _dr_checked_paths(self) -> list[str]:
        """Checked files in tree order (group by group)."""
        out = []
        for gid in self.dr_tree.get_children():
            for k in self.dr_tree.get_children(gid):
                p = self.fcs_paths[int(k[3:])]
                if p in self._dr_checked:
                    out.append(p)
        return out

    # ---------------------------------------------------------------- channels
    def _refresh_dimred_channels(self, channels: list[str], marker_names: dict[str, str]):
        if not hasattr(self, "dr_channel_lb"):
            return
        self._dr_marker_names.update(marker_names or {})
        if channels == self._dr_channels:
            return
        selected = {self._dr_channels[i] for i in self.dr_channel_lb.curselection()} \
            if self._dr_channels else set(self._dr_saved_channels)
        first = not self._dr_channels and not self._dr_saved_channels
        self._dr_channels = list(channels)
        self.dr_channel_lb.delete(0, "end")
        for i, ch in enumerate(channels):
            self.dr_channel_lb.insert("end", self._dr_label(ch))
            if ch in selected:
                self.dr_channel_lb.selection_set(i)
        if first:
            self._dr_select_fluor()

    def _dr_label(self, ch: str) -> str:
        marker = self._dr_marker_names.get(ch)
        return f"{marker} ({ch})" if marker else ch

    def _dr_select_fluor(self):
        self.dr_channel_lb.selection_clear(0, "end")
        for i, ch in enumerate(self._dr_channels):
            if not ch.startswith(_NON_FLUOR) and ch != QC_CHANNEL:
                self.dr_channel_lb.selection_set(i)

    # ---------------------------------------------------------------- method UI
    def _dr_update_method(self):
        m = self.dr_method_var.get()
        for w in self._dr_umap_w:
            w.grid() if m == METHOD_UMAP else w.grid_remove()
        for w in self._dr_tsne_w:
            w.grid() if m in (METHOD_TSNE, METHOD_OPTSNE) else w.grid_remove()
        hints = {
            METHOD_UMAP: "UMAP: erhält lokale und grobe globale Struktur, schnell. n_neighbors größer = mehr globale "
                         "Struktur; min_dist kleiner = kompaktere Cluster. Beim ersten Start wird ~1 min kompiliert.",
            METHOD_OPTSNE: "opt-SNE (Belkina et al. 2019): t-SNE mit Lernrate n/12 und automatischem Stopp von Early "
                           "Exaggeration und Optimierung — meist bessere Auftrennung in weniger Iterationen.",
            METHOD_TSNE: "t-SNE klassisch: 250 Iterationen Early Exaggeration + Rest bis max. Iterationen.",
            METHOD_PCA: "PCA: lineare Projektion, in Sekunden — gut für einen ersten Blick oder als Kontrolle.",
        }
        self.dr_method_hint.configure(text=hints.get(m, ""))

    # ---------------------------------------------------------------- counting / plan
    def _dr_counts_stale(self):
        self._dr_counts.clear()
        self._dr_sizes.clear()
        self._dr_update_tree_marks()

    def _dr_int(self, var: tk.StringVar, default: int | None = None) -> int | None:
        try:
            return int(float(var.get().strip()))
        except (ValueError, AttributeError):
            return default

    def _dr_n_for(self, mode: str) -> int | None:
        """N only matters for 'fest N' and 'pro Gruppe' (there: empty = size of the smallest group)."""
        return self._dr_int(self.dr_n_var) if mode in (SAMPLE_PER_FILE_N, SAMPLE_PER_GROUP) else None

    def _dr_update_plan(self):
        if not hasattr(self, "dr_plan_var"):
            return
        paths = self._dr_checked_paths() if hasattr(self, "dr_tree") else []
        mode = self.dr_mode_var.get()
        if not paths:
            self.dr_plan_var.set("Keine Datei angehakt.")
            return
        groups = [self._group_of(p) for p in paths]
        n_groups = len(set(groups))
        if any(p not in self._dr_counts for p in paths):
            self.dr_plan_var.set(f"{len(paths)} Datei(en) in {n_groups} Gruppe(n). 'Events zählen' zeigt die "
                                 "geplante Stichprobe vorab (sonst beim Berechnen).")
            return
        try:
            sizes, warns = plan_sample_sizes([self._dr_counts[p] for p in paths], groups, mode, self._dr_n_for(mode))
        except ValueError as exc:
            self.dr_plan_var.set(str(exc))
            return
        total = sum(sizes)
        text = f"Geplant: {total:,} Events aus {len(paths)} Datei(en) / {n_groups} Gruppe(n)."
        if warns:
            text += "  ⚠ " + " ".join(warns)
        if total > LARGE_N_WARNING:
            text += f"  ⚠ Mehr als {LARGE_N_WARNING:,} Events — die Berechnung kann sehr lange dauern."
        self.dr_plan_var.set(text)

    def _dr_population_indices(self, path: str, need_channels: list[str] | None = None,
                               source: str | None = None, qc_only: bool | None = None
                               ) -> tuple[np.ndarray, str | None]:
        """Row indices of the population (+ QC) in the file, and an error text.
        Defaults: the population / QC choice currently set in the tab."""
        fcs = self._get_data(path)
        df = fcs.df
        source = self.dr_pop_var.get() if source is None else source
        qc_only = bool(self.dr_qc_var.get()) if qc_only is None else qc_only
        mask, applied = self._named_population_mask(df, fcs.filename, source)
        if source != GATE_SOURCE_NONE and not applied:
            return np.array([], dtype=np.int64), f"{fcs.filename}: Gate-Set '{source}' gilt nicht für diese Datei"
        missing_gate = [a for a in applied if "Kanal fehlt" in a]
        if missing_gate:
            return np.array([], dtype=np.int64), f"{fcs.filename}: {missing_gate[0]}"
        if qc_only:
            if QC_CHANNEL not in df.columns:
                return np.array([], dtype=np.int64), f"{fcs.filename}: keine QC berechnet (Tab 'QC')"
            mask = mask & (df[QC_CHANNEL].to_numpy() >= 0.5)
        if need_channels:
            missing = [c for c in need_channels if c not in df.columns]
            if missing:
                return np.array([], dtype=np.int64), f"{fcs.filename}: Kanal fehlt: {', '.join(missing)}"
        return np.flatnonzero(mask), None

    def _dr_count_events(self):
        paths = self._dr_checked_paths()
        if not paths:
            return
        errors = []
        self.config(cursor="watch")
        try:
            for i, p in enumerate(paths):
                self.dr_status_var.set(f"Zähle {i + 1}/{len(paths)}: {os.path.basename(p)} ...")
                self.update_idletasks()
                idx, err = self._dr_population_indices(p)
                self._dr_counts[p] = len(idx)
                if err:
                    errors.append(err)
        finally:
            self.config(cursor="")
        self._dr_sizes.clear()
        self._dr_update_tree_marks()
        self.dr_status_var.set(f"{len(paths)} Datei(en) gezählt." + (f" {len(errors)} Hinweis(e)." if errors else ""))
        if errors:
            messagebox.showwarning("Hinweise", "\n".join(errors[:25]))

    # ---------------------------------------------------------------- compute
    def _dr_collect_params(self) -> dict | None:
        try:
            return {
                "n_neighbors": int(self.dr_nn_var.get()), "min_dist": float(self.dr_md_var.get()),
                "perplexity": float(self.dr_perp_var.get()), "max_iter": int(self.dr_iter_var.get()),
                "reproducible": bool(self.dr_repro_var.get()),
            }
        except ValueError:
            messagebox.showwarning("Ungültige Eingabe", "Die Methoden-Parameter müssen Zahlen sein.")
            return None

    def _dr_compute(self):
        if self._dr_thread is not None and self._dr_thread.is_alive():
            return
        paths = self._dr_checked_paths()
        if not paths:
            messagebox.showwarning("Keine Dateien", "Bitte mindestens eine Datei anhaken.")
            return
        channels = [self._dr_channels[i] for i in self.dr_channel_lb.curselection()]
        if len(channels) < 2:
            messagebox.showwarning("Zu wenige Kanäle", "Bitte mindestens zwei Kanäle auswählen.")
            return
        params = self._dr_collect_params()
        seed = self._dr_int(self.dr_seed_var)
        if params is None or seed is None:
            if seed is None:
                messagebox.showwarning("Ungültiger Seed", "Der Seed muss eine ganze Zahl sein.")
            return
        try:
            cofactor = float(self.dr_cof_var.get())
        except ValueError:
            messagebox.showwarning("Ungültiger Kofaktor", "Der Kofaktor muss eine Zahl sein.")
            return
        mode = self.dr_mode_var.get()
        n_fixed = self._dr_int(self.dr_n_var)
        if mode in (SAMPLE_PER_FILE_N,) and not n_fixed:
            messagebox.showwarning("N fehlt", "Für diesen Modus bitte N angeben.")
            return
        method = self.dr_method_var.get()
        transform = self.dr_transform_var.get()

        # ---- 1. population indices + sample plan (main thread: uses the data caches) ----
        cand: dict[str, np.ndarray] = {}
        errors = []
        self.config(cursor="watch")
        try:
            for i, p in enumerate(paths):
                self.dr_status_var.set(f"Lade {i + 1}/{len(paths)}: {os.path.basename(p)} ...")
                self.update_idletasks()
                idx, err = self._dr_population_indices(p, channels)
                if err:
                    errors.append(err)
                cand[p] = idx
                self._dr_counts[p] = len(idx)
        finally:
            self.config(cursor="")
        if errors:
            if not messagebox.askyesno(
                    "Hinweise", "\n".join(errors[:20]) + "\n\nDiese Dateien tragen keine Events bei. Trotzdem fortfahren?"):
                self._dr_update_tree_marks()
                return
        groups = [self._group_of(p) for p in paths]
        try:
            sizes, warns = plan_sample_sizes([len(cand[p]) for p in paths], groups, mode, self._dr_n_for(mode))
        except ValueError as exc:
            messagebox.showwarning("Stichprobe", str(exc))
            return
        total = sum(sizes)
        if total < 10:
            messagebox.showwarning("Zu wenige Events", f"Nur {total} Events in der Auswahl.")
            return
        if total > LARGE_N_WARNING and not messagebox.askyesno(
                "Viele Events", f"{total:,} Events — UMAP/t-SNE können damit sehr lange brauchen (und viel Speicher). "
                                "Trotzdem berechnen?"):
            return

        # ---- 2. draw + transform ----
        blocks, file_idx, event_idx = [], [], []
        for fi, (p, s) in enumerate(zip(paths, sizes)):
            if s <= 0:
                self._dr_sizes[p] = 0
                continue
            fcs = self._get_data(p)
            idx = draw_sample(cand[p], s, seed, rel_key(p, self.input_dir))
            ranges = fcs.channel_ranges or {}
            cols = [transform_values(fcs.df[ch].to_numpy(dtype=float)[idx], transform, cofactor, ranges.get(ch))
                    for ch in channels]
            blocks.append(np.column_stack(cols))
            file_idx.append(np.full(len(idx), fi, dtype=np.int32))
            event_idx.append(idx.astype(np.int64))
            self._dr_sizes[p] = len(idx)
            self._dr_marker_names.update(fcs.marker_names or {})
        values = np.vstack(blocks)
        file_idx = np.concatenate(file_idx)
        event_idx = np.concatenate(event_idx)
        finite = np.isfinite(values).all(axis=1)
        if not finite.all():
            warns.append(f"{int((~finite).sum()):,} Events mit ungültigen Werten (NaN) entfernt.")
            values, file_idx, event_idx = values[finite], file_idx[finite], event_idx[finite]
        X = zscore(values) if self.dr_z_var.get() else values
        self._dr_update_tree_marks()

        name = self.dr_name_var.get().strip() or f"{method.split(' ')[0]} {time.strftime('%Y-%m-%d %H-%M')}"
        meta_params = {
            "population": self.dr_pop_var.get(), "qc_only": bool(self.dr_qc_var.get()), "sample_mode": mode,
            "n": n_fixed, "seed": seed, "transform": transform, "cofactor": cofactor,
            "zscore": bool(self.dr_z_var.get()), "method_params": params, "compensation": self.comp_mode,
            "sample_sizes": {rel_key(p, self.input_dir): int(s) for p, s in zip(paths, sizes)},
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._dr_save_settings({
            "population": self.dr_pop_var.get(), "qc_only": bool(self.dr_qc_var.get()), "mode": mode,
            "n": self.dr_n_var.get(), "seed": seed, "channels": channels, "transform": transform,
            "cofactor": cofactor, "zscore": bool(self.dr_z_var.get()), "method": method, "params": params,
        })
        self._dr_pending = dict(
            name=name, method=method, file_idx=file_idx, event_idx=event_idx,
            files=[rel_key(p, self.input_dir) for p in paths], groups=groups, channels=channels,
            labels=[self._dr_label(c) for c in channels], values=values.astype(np.float32), params=meta_params,
            warns=warns,
        )

        # ---- 3. embed in a worker thread ----
        self._dr_cancel.clear()
        q = self._dr_queue = queue.Queue()

        def work():
            try:
                coords, info = compute_embedding(
                    X, method, params, seed=seed, progress=lambda t: q.put(("progress", t)),
                    cancel=self._dr_cancel.is_set)
                q.put(("done", (coords, info)))
            except Cancelled:
                q.put(("cancelled", None))
            except Exception as exc:  # report every failure to the GUI thread
                q.put(("error", f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc(limit=4)}"))

        self._dr_thread = threading.Thread(target=work, daemon=True)
        self._dr_thread.start()
        self.dr_run_btn.configure(state="disabled")
        self.dr_cancel_btn.configure(state="normal" if method in (METHOD_TSNE, METHOD_OPTSNE) else "disabled")
        self.dr_progress.start(12)
        self._dr_t0 = time.time()
        self.dr_status_var.set(f"{method}: starte mit {len(values):,} Events × {len(channels)} Kanälen ...")
        self.after(150, self._dr_poll)

    def _dr_request_cancel(self):
        self._dr_cancel.set()
        self.dr_status_var.set("Abbruch angefordert ...")

    def _dr_poll(self):
        done = None
        try:
            while True:
                kind, payload = self._dr_queue.get_nowait()
                if kind == "progress":
                    self.dr_status_var.set(f"{payload}  [{time.time() - self._dr_t0:.0f} s]")
                else:
                    done = (kind, payload)
        except queue.Empty:
            pass
        if done is None:
            self.after(200, self._dr_poll)
            return
        self.dr_progress.stop()
        self.dr_run_btn.configure(state="normal")
        self.dr_cancel_btn.configure(state="disabled")
        kind, payload = done
        pending, self._dr_pending = self._dr_pending, None
        if kind == "cancelled":
            self.dr_status_var.set("Berechnung abgebrochen.")
            return
        if kind == "error":
            self.dr_status_var.set("Berechnung fehlgeschlagen.")
            messagebox.showerror("Fehler bei der Berechnung", payload)
            return
        coords, info = payload
        warns = pending.pop("warns")
        pending["params"]["result_info"] = info
        res = EmbeddingResult(coords=coords, **pending)
        try:
            path = save_result(res, self._dr_dir())
            saved = f" Gespeichert: {path}"
        except OSError as exc:
            saved = f" (nicht gespeichert: {exc})"
        self._dr_gate_stop()
        self._dr_result = res
        self._dr_refresh_results(select=res.name)
        self._dr_after_result_change()
        self.dr_status_var.set(f"{res.method}: {res.n_events:,} Events in {info.get('seconds', 0):.0f} s.{saved}"
                               + ("  ⚠ " + " ".join(warns) if warns else ""))

    # ---------------------------------------------------------------- results
    def _dr_refresh_results(self, select: str | None = None):
        if not hasattr(self, "dr_result_combo"):
            return
        self._dr_results = list_results(self._dr_dir()) if self.input_dir else []
        names = [n for n, _ in self._dr_results]
        self.dr_result_combo["values"] = names
        if select is not None:
            from dimred import safe_name

            target = safe_name(select)
            self.dr_result_var.set(target if target in names else "")
        elif self.dr_result_var.get() not in names:
            self.dr_result_var.set("")

    def _dr_load_selected(self):
        name = self.dr_result_var.get()
        path = dict(self._dr_results).get(name)
        if not path:
            return
        self._dr_gate_stop()
        try:
            self._dr_result = load_result(path)
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror("Laden fehlgeschlagen", str(exc))
            return
        res = self._dr_result
        info = res.params.get("result_info", {})
        self.dr_status_var.set(
            f"Geladen: {res.name} — {res.method}, {res.n_events:,} Events, {len(res.files)} Datei(en), "
            f"Population '{res.params.get('population', '?')}', erstellt {res.params.get('created', '?')}"
            + (f", {info['seconds']:.0f} s" if "seconds" in info else "")
            + (f", {len(res.clusterings)} Clustering(s), {len(res.gates)} Gate(s)"
               if res.clusterings or res.gates else ""))
        self._dr_after_result_change()

    def _dr_delete_selected(self):
        name = self.dr_result_var.get()
        path = dict(self._dr_results).get(name)
        if not path or not messagebox.askyesno("Ergebnis löschen", f"Gespeichertes Ergebnis '{name}' löschen?"):
            return
        try:
            os.remove(path)
        except OSError as exc:
            messagebox.showerror("Löschen fehlgeschlagen", str(exc))
            return
        if self._dr_result is not None and safe_name(self._dr_result.name) == name:
            self._dr_gate_stop()
            self._dr_result = None
        self._dr_refresh_results()
        self._dr_after_result_change()

    def _dr_export_csv(self):
        res = self._dr_result
        if res is None:
            messagebox.showinfo("Kein Ergebnis", "Es ist noch kein Ergebnis berechnet oder geladen.")
            return
        from dimred import safe_name

        path = filedialog.asksaveasfilename(
            title="Einbettung exportieren", defaultextension=".csv", filetypes=[("CSV", "*.csv")],
            initialdir=self._ensure_exports_dir(), initialfile=f"{safe_name(res.name)}.csv")
        if not path:
            return
        try:
            res.to_frame().to_csv(path, index=False, encoding="utf-8-sig")
        except PermissionError:
            messagebox.showerror("Datei gesperrt", f"Die Datei ist vermutlich noch geöffnet:\n{path}")
            return
        self.dr_status_var.set(f"Exportiert: {path} (Koordinaten, Datei, Gruppe, Event-Nr. und transformierte Werte)")

    # ---------------------------------------------------------------- drawing
    def _dr_prepare_color_options(self):
        res = self._dr_result
        opts = [COLOR_GROUP, COLOR_FILE, COLOR_DENSITY]
        if res is not None:
            opts += [f"{COLOR_CLUSTER_PREFIX}{cl['name']}" for cl in res.clusterings]
            opts += [COLOR_GATES] if res.gates else []
            opts += list(res.labels)
        self.dr_color_combo["values"] = opts
        if self.dr_color_var.get() not in opts:
            self.dr_color_var.set(COLOR_GROUP)

    def _dr_group_order(self, res: EmbeddingResult) -> list[str]:
        present = list(dict.fromkeys(res.groups))
        order = [g for g in self.group_order if g in present]
        order += [g for g in present if g not in order and g != UNGROUPED]
        if UNGROUPED in present:
            order.append(UNGROUPED)
        return order

    def _dr_draw(self):
        if not hasattr(self, "dr_figure"):
            return
        if getattr(self, "_dr_selector", None) is not None:
            self._dr_gate_stop("Gate-Zeichnen beendet, weil der Plot neu gezeichnet wurde.")
        fig = self.dr_figure
        fig.clear()
        self._dr_main_ax = None
        # constrained layout leaves room for colorbar and the legend outside the axes
        fig.set_layout_engine("constrained")
        res = self._dr_result
        if res is None:
            ax = fig.add_subplot(111)
            ax.axis("off")
            ax.text(0.5, 0.5, "Noch kein Ergebnis.\nLinks Dateien, Population, Kanäle und Methode wählen und "
                              "'Berechnen' klicken —\noder oben ein gespeichertes Ergebnis laden.",
                    ha="center", va="center", color="#555")
            self.dr_canvas.draw_idle()
            return
        n = res.n_events
        size_txt = self.dr_size_var.get().strip()
        try:
            size = float(size_txt)
        except ValueError:
            size = float(np.clip(30000.0 / max(n, 1), 0.3, 6.0))
        color_by = self.dr_color_var.get()
        groups_order = self._dr_group_order(res)
        ev_groups = res.event_groups()
        perm = np.random.default_rng(0).permutation(n)  # no file/group systematically drawn on top
        xy = res.coords
        short = res.method_short

        # colors
        legend = []
        cluster_labels = None
        cvals = None
        rgba = None
        cmap = "turbo"
        vmin = vmax = None
        if color_by == COLOR_GROUP:
            colors = {g: default_color(i) for i, g in enumerate(groups_order)}
            from matplotlib.colors import to_rgba_array

            rgba = to_rgba_array([colors[g] for g in ev_groups])
            legend = [(g, colors[g]) for g in groups_order]
        elif color_by == COLOR_FILE:
            from matplotlib.colors import to_rgba_array

            fcolors = [default_color(i) for i in range(len(res.files))]
            rgba = to_rgba_array(fcolors)[res.file_idx]
            legend = [(os.path.splitext(os.path.basename(f))[0], fcolors[i]) for i, f in enumerate(res.files)]
        elif color_by == COLOR_DENSITY:
            H, xe, ye = np.histogram2d(xy[:, 0], xy[:, 1], bins=200)
            xi = np.clip(np.searchsorted(xe, xy[:, 0], side="right") - 1, 0, 199)
            yi = np.clip(np.searchsorted(ye, xy[:, 1], side="right") - 1, 0, 199)
            cvals = np.log1p(H[xi, yi])
            perm = np.argsort(cvals)  # densest on top
        elif color_by.startswith(COLOR_CLUSTER_PREFIX) and any(
                cl["name"] == color_by[len(COLOR_CLUSTER_PREFIX):] for cl in res.clusterings):
            from matplotlib.colors import to_rgba_array

            cl = next(c for c in res.clusterings if c["name"] == color_by[len(COLOR_CLUSTER_PREFIX):])
            ccols = [cluster_color(i) for i in range(len(cl["names"]))]
            rgba = to_rgba_array(ccols)[cl["labels"]]
            legend = list(zip(cl["names"], ccols))
            cluster_labels = cl
        elif color_by == COLOR_GATES and res.gates:
            from matplotlib.colors import to_rgba_array

            rgba = np.tile(to_rgba_array(["#d0d0d0"]), (n, 1))
            inside = np.zeros(n, dtype=bool)
            for i, g in enumerate(res.gates):  # later gates are drawn over earlier ones where they overlap
                m = gate_mask(xy, g["vertices"])
                rgba[m] = to_rgba_array([gate_color(i)])[0]
                inside |= m
            perm = np.concatenate([perm[~inside[perm]], perm[inside[perm]]])  # gated events on top
            legend = [(g["name"], gate_color(i)) for i, g in enumerate(res.gates)] + [("außerhalb", "#d0d0d0")]
        elif color_by in res.labels:
            cvals = res.values[:, res.labels.index(color_by)].astype(float)
            vmin, vmax = np.nanpercentile(cvals, [1, 99])
            cmap = "viridis"

        def scatter(ax, sel):
            idx = perm[np.isin(perm, sel, assume_unique=True)] if sel is not None else perm
            if rgba is not None:
                return ax.scatter(xy[idx, 0], xy[idx, 1], s=size, c=rgba[idx], lw=0, rasterized=True)
            return ax.scatter(xy[idx, 0], xy[idx, 1], s=size, c=cvals[idx], cmap=cmap, vmin=vmin, vmax=vmax,
                              lw=0, rasterized=True)

        def style(ax, title=None):
            ax.set_xlabel(f"{short}_1", fontsize=9)
            ax.set_ylabel(f"{short}_2", fontsize=9)
            ax.tick_params(labelsize=7)
            if title:
                ax.set_title(title, fontsize=9)

        mappable = None
        if self.dr_split_var.get() and len(groups_order) > 1:
            k = len(groups_order)
            cols = int(math.ceil(math.sqrt(k)))
            rows = int(math.ceil(k / cols))
            first = None
            pad_x = (xy[:, 0].max() - xy[:, 0].min()) * 0.03
            pad_y = (xy[:, 1].max() - xy[:, 1].min()) * 0.03
            for i, g in enumerate(groups_order):
                ax = fig.add_subplot(rows, cols, i + 1, sharex=first, sharey=first)
                first = first or ax
                sel = np.flatnonzero(ev_groups == g)
                ax.scatter(xy[:, 0], xy[:, 1], s=size * 0.6, c="#dddddd", lw=0, rasterized=True)
                mappable = scatter(ax, sel)
                style(ax, f"{g}  (n={len(sel):,})")
                ax.set_xlim(xy[:, 0].min() - pad_x, xy[:, 0].max() + pad_x)
                ax.set_ylim(xy[:, 1].min() - pad_y, xy[:, 1].max() + pad_y)
        else:
            ax = fig.add_subplot(111)
            self._dr_main_ax = ax
            mappable = scatter(ax, None)
            style(ax, f"{res.name} — {res.method}, {n:,} Events")
            if cluster_labels is not None and len(cluster_labels["names"]) <= 60:
                import matplotlib.patheffects as pe

                for i, nm in enumerate(cluster_labels["names"]):
                    sel = cluster_labels["labels"] == i
                    if sel.any():
                        cx, cy = np.median(xy[sel], axis=0)
                        ax.text(cx, cy, nm, fontsize=8, fontweight="bold", ha="center", va="center",
                                path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
            if legend:
                from matplotlib.lines import Line2D

                shown = legend[:25]
                handles = [Line2D([], [], marker="o", ls="", color=c, markersize=6, label=lab) for lab, c in shown]
                title = None if len(legend) <= 25 else f"(erste 25 von {len(legend)})"
                ax.legend(handles=handles, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False,
                          title=title, title_fontsize=7)
        self._dr_draw_gates([a for a in fig.axes])
        if cvals is not None and mappable is not None and color_by != COLOR_DENSITY:
            cb = fig.colorbar(mappable, ax=fig.axes, shrink=0.8)
            cb.set_label(color_by, fontsize=8)
            cb.ax.tick_params(labelsize=7)
        self.dr_canvas.draw_idle()
