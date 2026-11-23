"""Clustering, gates on the embedding, cluster heatmap and frequencies.

Part of the Dimensionsreduktion tab (see dimred_tab.py). Everything works on
the currently loaded EmbeddingResult (self._dr_result); clusterings and gates
are stored inside the result file, so they come back when the result is
reloaded.
"""
from __future__ import annotations

import math
import os
import queue
import threading
import time
import tkinter as tk
import traceback
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from clustering import (
    CL_DEFAULTS,
    CL_FLOWSOM,
    CL_KMEANS,
    CL_LEIDEN,
    CL_METHODS,
    CL_ON,
    CL_ON_EMBEDDING,
    CL_ON_MARKERS,
    HM_SCALE_01,
    HM_SCALE_RAW,
    HM_SCALE_Z,
    HM_SCALES,
    POP_GATES,
    cluster_color,
    frequency_table,
    gate_mask,
    leaf_order,
    median_matrix,
    populations,
    run_clustering,
    scale_matrix,
)
from dimred import save_result, safe_name, zscore
from histogram_overlay import default_color

ALL_GROUPS = "Alle Gruppen"
FREQ_STACK_GROUP = "Gestapelt je Gruppe (Mittel der Dateien)"
FREQ_STACK_FILE = "Gestapelt je Datei"
FREQ_PER_POP = "Je Population: Dateien nach Gruppe"
FREQ_MODES = [FREQ_PER_POP, FREQ_STACK_GROUP, FREQ_STACK_FILE]
MAX_PANELS = 36


def gate_color(i: int) -> str:
    return ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf",
            "#bcbd22", "#7f7f7f"][i % 10]


class DimRedClusterMixin:
    """Clustering / gating / heatmap / frequency part of the Dimensionsreduktion tab."""

    # ================================================================ UI
    def _build_dr_cluster_bars(self, parent):
        self._dr_cl_thread: threading.Thread | None = None
        self._dr_cl_queue: queue.Queue = queue.Queue()
        self._dr_selector = None

        cl = ttk.LabelFrame(parent, text="Clustering & Gates (auf den Events dieses Ergebnisses)")
        cl.pack(fill="x", padx=4, pady=2)
        r1 = ttk.Frame(cl)
        r1.pack(fill="x", padx=2, pady=2)
        ttk.Label(r1, text="Methode:").pack(side="left")
        self.dr_cl_method_var = tk.StringVar(value=CL_FLOWSOM)
        mc = ttk.Combobox(r1, textvariable=self.dr_cl_method_var, values=CL_METHODS, state="readonly", width=25)
        mc.pack(side="left", padx=4)
        mc.bind("<<ComboboxSelected>>", lambda e: self._dr_cl_update_method())
        ttk.Label(r1, text="auf:").pack(side="left")
        self.dr_cl_on_var = tk.StringVar(value=CL_ON_MARKERS)
        ttk.Combobox(r1, textvariable=self.dr_cl_on_var, values=CL_ON, state="readonly", width=17).pack(
            side="left", padx=4)
        r1b = ttk.Frame(cl)
        r1b.pack(fill="x", padx=2, pady=(0, 2))
        self._dr_cl_param_row = r1b
        self.dr_cl_k_var = tk.StringVar(value=str(CL_DEFAULTS["k"]))
        self.dr_cl_som_var = tk.StringVar(value=str(CL_DEFAULTS["som_dim"]))
        self.dr_cl_nn_var = tk.StringVar(value=str(CL_DEFAULTS["n_neighbors"]))
        self.dr_cl_res_var = tk.StringVar(value=f"{CL_DEFAULTS['resolution']:g}")
        self._dr_cl_param_w = {}
        for key, text, var, w in (("k", "Cluster k:", self.dr_cl_k_var, 4),
                                  ("som", "SOM-Gitter:", self.dr_cl_som_var, 4),
                                  ("nn", "Nachbarn:", self.dr_cl_nn_var, 4),
                                  ("res", "Auflösung:", self.dr_cl_res_var, 5)):
            f = ttk.Frame(r1b)
            ttk.Label(f, text=text).pack(side="left")
            ttk.Entry(f, textvariable=var, width=w).pack(side="left", padx=(2, 0))
            self._dr_cl_param_w[key] = f
        self._dr_cl_run_btn = ttk.Button(r1b, text="Clustern", command=self._dr_cluster_compute)
        self._dr_cl_run_btn.pack(side="right")
        self._dr_cl_anchor = self._dr_cl_run_btn

        r2 = ttk.Frame(cl)
        r2.pack(fill="x", padx=2, pady=(0, 2))
        ttk.Label(r2, text="Populationen:").pack(side="left")
        self.dr_popsrc_var = tk.StringVar(value="")
        self.dr_popsrc_combo = ttk.Combobox(r2, textvariable=self.dr_popsrc_var, state="readonly", width=24)
        self.dr_popsrc_combo.pack(side="left", padx=4)
        self.dr_popsrc_combo.bind("<<ComboboxSelected>>", lambda e: self._dr_on_popsrc_changed())
        ttk.Button(r2, text="Cluster benennen...", command=self._dr_cl_rename_dialog).pack(side="left")
        ttk.Button(r2, text="Löschen", command=self._dr_cl_delete).pack(side="left", padx=2)

        r3 = ttk.Frame(cl)
        r3.pack(fill="x", padx=2, pady=(0, 2))
        self.dr_gate_btn = ttk.Button(r3, text="Polygon-Gate zeichnen", command=self._dr_gate_toggle)
        self.dr_gate_btn.pack(side="left")
        ttk.Label(r3, text="Gate:").pack(side="left", padx=(6, 0))
        self.dr_gate_var = tk.StringVar(value="")
        self.dr_gate_combo = ttk.Combobox(r3, textvariable=self.dr_gate_var, state="readonly", width=14)
        self.dr_gate_combo.pack(side="left", padx=4)
        ttk.Button(r3, text="Umbenennen", command=self._dr_gate_rename).pack(side="left")
        ttk.Button(r3, text="Löschen", command=self._dr_gate_delete).pack(side="left", padx=2)
        self.dr_show_gates_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(r3, text="Gates zeigen", variable=self.dr_show_gates_var,
                        command=self._dr_draw).pack(side="left", padx=6)

        r4 = ttk.Frame(cl)
        r4.pack(fill="x", padx=2, pady=(0, 2))
        ttk.Button(r4, text="Auf alle Events übertragen...", command=self._dr_transfer_dialog).pack(side="left")
        ttk.Label(r4, text="→ Cluster/Gates als Kanal + Gate-Set in allen Tabs", foreground="#777").pack(
            side="left", padx=6)
        self._dr_cl_update_method()

    def _dr_cl_update_method(self):
        m = self.dr_cl_method_var.get()
        show = {CL_FLOWSOM: ("k", "som"), CL_LEIDEN: ("nn", "res"), CL_KMEANS: ("k",)}.get(m, ())
        for key, f in self._dr_cl_param_w.items():
            f.pack_forget()
        for key in ("k", "som", "nn", "res"):
            if key in show:
                self._dr_cl_param_w[key].pack(side="left", padx=4, before=self._dr_cl_anchor)

    def _build_dr_heatmap_tab(self, nb: ttk.Notebook):
        tab = ttk.Frame(nb)
        nb.add(tab, text="Heatmap (Marker je Population)")
        bar = ttk.Frame(tab)
        bar.pack(fill="x", padx=4, pady=2)
        ttk.Label(bar, text="Werte:").pack(side="left")
        self.dr_hm_scale_var = tk.StringVar(value=HM_SCALE_01)
        c = ttk.Combobox(bar, textvariable=self.dr_hm_scale_var, values=HM_SCALES, state="readonly", width=20)
        c.pack(side="left", padx=4)
        c.bind("<<ComboboxSelected>>", lambda e: self._dr_draw_heatmap())
        ttk.Label(bar, text="Events:").pack(side="left")
        self.dr_hm_group_var = tk.StringVar(value=ALL_GROUPS)
        self.dr_hm_group_combo = ttk.Combobox(bar, textvariable=self.dr_hm_group_var, state="readonly", width=18)
        self.dr_hm_group_combo.pack(side="left", padx=4)
        self.dr_hm_group_combo.bind("<<ComboboxSelected>>", lambda e: self._dr_draw_heatmap())
        bar = ttk.Frame(tab)
        bar.pack(fill="x", padx=4, pady=(0, 2))
        self.dr_hm_rows_var = tk.BooleanVar(value=True)
        self.dr_hm_cols_var = tk.BooleanVar(value=False)
        self.dr_hm_text_var = tk.BooleanVar(value=True)
        for text, var in (("Zeilen sortieren", self.dr_hm_rows_var), ("Marker sortieren", self.dr_hm_cols_var),
                          ("Werte anzeigen", self.dr_hm_text_var)):
            ttk.Checkbutton(bar, text=text, variable=var, command=self._dr_draw_heatmap).pack(side="left", padx=3)
        ttk.Button(bar, text="Kopieren", command=lambda: self._copy_to_clipboard(
            self.dr_hm_figure, self.dr_status_var)).pack(side="right")
        ttk.Button(bar, text="Plot exportieren...", command=lambda: self._open_plot_export(
            self.dr_hm_figure, self.dr_hm_canvas, suffix="heatmap", status_var=self.dr_status_var)).pack(
            side="right", padx=4)
        ttk.Button(bar, text="CSV...", command=self._dr_export_heatmap_csv).pack(side="right")
        self.dr_hm_figure = Figure(figsize=(7, 6))
        self.dr_hm_canvas = FigureCanvasTkAgg(self.dr_hm_figure, master=tab)
        self.dr_hm_canvas.get_tk_widget().pack(fill="both", expand=True)

    def _build_dr_freq_tab(self, nb: ttk.Notebook):
        tab = ttk.Frame(nb)
        nb.add(tab, text="Häufigkeiten je Gruppe")
        bar = ttk.Frame(tab)
        bar.pack(fill="x", padx=4, pady=2)
        ttk.Label(bar, text="Darstellung:").pack(side="left")
        self.dr_fq_mode_var = tk.StringVar(value=FREQ_PER_POP)
        c = ttk.Combobox(bar, textvariable=self.dr_fq_mode_var, values=FREQ_MODES, state="readonly", width=36)
        c.pack(side="left", padx=4)
        c.bind("<<ComboboxSelected>>", lambda e: self._dr_draw_freq())
        self.dr_fq_test_var = tk.BooleanVar(value=True)
        bar = ttk.Frame(tab)
        bar.pack(fill="x", padx=4, pady=(0, 2))
        ttk.Checkbutton(bar, text="Kruskal-Wallis p (unkorrigiert)", variable=self.dr_fq_test_var,
                        command=self._dr_draw_freq).pack(side="left", padx=4)
        ttk.Button(bar, text="Kopieren", command=lambda: self._copy_to_clipboard(
            self.dr_fq_figure, self.dr_status_var)).pack(side="right")
        ttk.Button(bar, text="Plot exportieren...", command=lambda: self._open_plot_export(
            self.dr_fq_figure, self.dr_fq_canvas, suffix="haeufigkeiten", status_var=self.dr_status_var)).pack(
            side="right", padx=4)
        ttk.Button(bar, text="CSV...", command=self._dr_export_freq_csv).pack(side="right")
        self.dr_fq_figure = Figure(figsize=(7, 6))
        self.dr_fq_canvas = FigureCanvasTkAgg(self.dr_fq_figure, master=tab)
        self.dr_fq_canvas.get_tk_widget().pack(fill="both", expand=True)

    # ================================================================ state
    def _dr_cl_refresh(self, select: str | None = None):
        """Fill the population/gate combos from the current result."""
        if not hasattr(self, "dr_popsrc_combo"):
            return
        res = self._dr_result
        names = [cl["name"] for cl in res.clusterings] if res is not None else []
        if res is not None and res.gates:
            names.append(POP_GATES)
        self.dr_popsrc_combo["values"] = names
        if select is not None and select in names:
            self.dr_popsrc_var.set(select)
        elif self.dr_popsrc_var.get() not in names:
            self.dr_popsrc_var.set(names[0] if names else "")
        gates = [g["name"] for g in res.gates] if res is not None else []
        self.dr_gate_combo["values"] = gates
        if self.dr_gate_var.get() not in gates:
            self.dr_gate_var.set(gates[-1] if gates else "")
        groups = self._dr_group_order(res) if res is not None else []
        self.dr_hm_group_combo["values"] = [ALL_GROUPS] + groups
        if self.dr_hm_group_var.get() not in [ALL_GROUPS] + groups:
            self.dr_hm_group_var.set(ALL_GROUPS)

    def _dr_on_popsrc_changed(self):
        src = self.dr_popsrc_var.get()
        if src and src != POP_GATES:
            self.dr_color_var.set(f"Cluster: {src}")
        self._dr_draw()
        self._dr_draw_views()

    def _dr_save_current(self):
        res = self._dr_result
        if res is None:
            return
        try:
            save_result(res, self._dr_dir())
        except OSError as exc:
            messagebox.showerror("Speichern fehlgeschlagen", str(exc))

    def _dr_after_result_change(self, popsrc: str | None = None):
        self._dr_cl_refresh(select=popsrc)
        self._dr_prepare_color_options()
        self._dr_draw()
        self._dr_draw_views()

    def _dr_draw_views(self):
        self._dr_draw_heatmap()
        self._dr_draw_freq()

    # ================================================================ clustering
    def _dr_cluster_compute(self):
        res = self._dr_result
        if res is None:
            messagebox.showinfo("Kein Ergebnis", "Bitte zuerst eine Einbettung berechnen oder laden.")
            return
        if self._dr_cl_thread is not None and self._dr_cl_thread.is_alive():
            return
        method = self.dr_cl_method_var.get()
        try:
            params = {"k": int(self.dr_cl_k_var.get()), "som_dim": int(self.dr_cl_som_var.get()),
                      "n_neighbors": int(self.dr_cl_nn_var.get()), "resolution": float(self.dr_cl_res_var.get())}
        except ValueError:
            messagebox.showwarning("Ungültige Eingabe", "Die Clustering-Parameter müssen Zahlen sein.")
            return
        if params["k"] < 2 or params["som_dim"] < 2 or params["n_neighbors"] < 2 or params["resolution"] <= 0:
            messagebox.showwarning("Ungültige Eingabe", "k, SOM-Gitter und Nachbarn ≥ 2, Auflösung > 0.")
            return
        seed = self._dr_int(self.dr_seed_var, 42)
        on = self.dr_cl_on_var.get()
        if on == CL_ON_EMBEDDING:
            X = res.coords
        else:
            X = zscore(res.values) if res.params.get("zscore") else res.values
        short = {CL_FLOWSOM: f"FlowSOM k={params['k']}", CL_LEIDEN: f"Leiden r={params['resolution']:g}",
                 CL_KMEANS: f"kMeans k={params['k']}"}[method]
        name = short + (" (2D)" if on == CL_ON_EMBEDDING else "")
        old = next((c for c in res.clusterings if c["name"] == name), None)
        if old is not None and any(nm != f"C{i + 1}" for i, nm in enumerate(old["names"])):
            if not messagebox.askyesno("Clustering ersetzen",
                                       f"'{name}' gibt es schon, mit selbst vergebenen Cluster-Namen. Neu berechnen "
                                       "und die Namen verwerfen?"):
                return
        used = {k: params[k] for k in {CL_FLOWSOM: ("k", "som_dim"), CL_LEIDEN: ("n_neighbors", "resolution"),
                                       CL_KMEANS: ("k",)}[method]}
        q = self._dr_cl_queue = queue.Queue()

        def work():
            try:
                labels, info = run_clustering(X, method, used, seed=seed, report=lambda t: q.put(("progress", t)))
                q.put(("done", (labels, info)))
            except Exception as exc:  # report every failure to the GUI thread
                q.put(("error", f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc(limit=4)}"))

        self._dr_cl_job = dict(res=res, name=name, method=method, params=dict(used, on=on, seed=seed))
        self._dr_cl_thread = threading.Thread(target=work, daemon=True)
        self._dr_cl_thread.start()
        self._dr_cl_run_btn.configure(state="disabled")
        self._dr_cl_t0 = time.time()
        self.dr_status_var.set(f"{name}: starte mit {res.n_events:,} Events ...")
        self.after(150, self._dr_cl_poll)

    def _dr_cl_poll(self):
        done = None
        try:
            while True:
                kind, payload = self._dr_cl_queue.get_nowait()
                if kind == "progress":
                    self.dr_status_var.set(f"{payload}  [{time.time() - self._dr_cl_t0:.0f} s]")
                else:
                    done = (kind, payload)
        except queue.Empty:
            pass
        if done is None:
            self.after(200, self._dr_cl_poll)
            return
        self._dr_cl_run_btn.configure(state="normal")
        kind, payload = done
        job = self._dr_cl_job
        if kind == "error":
            self.dr_status_var.set("Clustering fehlgeschlagen.")
            messagebox.showerror("Fehler beim Clustering", payload)
            return
        labels, info = payload
        res = job["res"]
        entry = {"name": job["name"], "method": job["method"], "params": job["params"], "info": info,
                 "names": [f"C{i + 1}" for i in range(info["n_clusters"])], "labels": labels.astype(np.int32)}
        res.clusterings = [c for c in res.clusterings if c["name"] != job["name"]] + [entry]
        if res is self._dr_result:
            self._dr_save_current()
            self.dr_color_var.set(f"Cluster: {job['name']}")
            self._dr_after_result_change(popsrc=job["name"])
        else:  # another result was loaded meanwhile: still store it with its own result
            save_result(res, self._dr_dir())
        self.dr_status_var.set(f"{job['name']}: {info['n_clusters']} Cluster in {info['seconds']:.0f} s "
                               f"(gespeichert im Ergebnis '{res.name}').")

    def _dr_cl_delete(self):
        res = self._dr_result
        src = self.dr_popsrc_var.get()
        if res is None or not src:
            return
        if src == POP_GATES:
            if not messagebox.askyesno("Gates löschen", f"Alle {len(res.gates)} Gates dieses Ergebnisses löschen?"):
                return
            res.gates = []
        else:
            if not messagebox.askyesno("Clustering löschen", f"Clustering '{src}' löschen?"):
                return
            res.clusterings = [c for c in res.clusterings if c["name"] != src]
            if self.dr_color_var.get() == f"Cluster: {src}":
                self.dr_color_var.set("Gruppe")
        self._dr_save_current()
        self._dr_after_result_change()

    def _dr_cl_rename_dialog(self):
        res = self._dr_result
        src = self.dr_popsrc_var.get()
        cl = next((c for c in (res.clusterings if res else []) if c["name"] == src), None)
        if cl is None:
            messagebox.showinfo("Cluster benennen", "Bitte oben unter 'Populationen' ein Clustering wählen "
                                                    "(Gates werden über 'Umbenennen' rechts benannt).")
            return
        sizes = np.bincount(cl["labels"], minlength=len(cl["names"]))
        top = tk.Toplevel(self)
        top.title(f"Cluster benennen — {src}")
        top.transient(self.winfo_toplevel())
        ttk.Label(top, text="Zeile wählen, Namen eingeben, Enter. Tipp: die Heatmap zeigt, welche Marker ein "
                            "Cluster exprimiert.", wraplength=380).pack(padx=8, pady=(8, 4), anchor="w")
        tv = ttk.Treeview(top, columns=("n", "name"), show="headings", height=min(18, len(sizes)))
        tv.heading("n", text="Events")
        tv.heading("name", text="Name")
        tv.column("n", width=80, anchor="e")
        tv.column("name", width=260)
        for i, nm in enumerate(cl["names"]):
            tv.insert("", "end", iid=str(i), values=(f"{sizes[i]:,}", nm))
        tv.pack(fill="both", expand=True, padx=8)
        var = tk.StringVar()
        ent = ttk.Entry(top, textvariable=var, width=40)
        ent.pack(padx=8, pady=4, fill="x")

        def on_sel(_e=None):
            sel = tv.selection()
            if sel:
                var.set(tv.item(sel[0], "values")[1])
                ent.focus_set()
                ent.select_range(0, "end")

        def apply(_e=None):
            sel = tv.selection()
            new = var.get().strip()
            if not sel or not new:
                return
            i = int(sel[0])
            if new in cl["names"] and cl["names"].index(new) != i:
                messagebox.showwarning("Name vergeben", f"'{new}' gibt es schon.", parent=top)
                return
            cl["names"][i] = new
            tv.item(sel[0], values=(f"{sizes[i]:,}", new))
            nxt = tv.next(sel[0])
            if nxt:
                tv.selection_set(nxt)
                tv.see(nxt)

        def close():
            self._dr_save_current()
            self._dr_after_result_change(popsrc=src)
            top.destroy()

        tv.bind("<<TreeviewSelect>>", on_sel)
        ent.bind("<Return>", apply)
        bb = ttk.Frame(top)
        bb.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Button(bb, text="Übernehmen", command=apply).pack(side="left")
        ttk.Button(bb, text="Fertig", command=close).pack(side="right")
        top.protocol("WM_DELETE_WINDOW", close)
        if sizes.size:
            tv.selection_set("0")

    # ================================================================ gates
    def _dr_gate_toggle(self):
        if self._dr_selector is not None:
            self._dr_gate_stop("Gate-Zeichnen abgebrochen.")
            return
        if self._dr_result is None:
            messagebox.showinfo("Kein Ergebnis", "Bitte zuerst eine Einbettung berechnen oder laden.")
            return
        from matplotlib.widgets import PolygonSelector

        self.dr_view_nb.select(0)
        if self.dr_split_var.get():
            self.dr_split_var.set(False)
            self._dr_draw()
        mode = str(getattr(self.dr_toolbar, "mode", "")).lower()
        if "pan" in mode:
            self.dr_toolbar.pan()
        elif "zoom" in mode:
            self.dr_toolbar.zoom()
        ax = self._dr_main_ax
        if ax is None:
            return
        self._dr_selector = PolygonSelector(
            ax, self._dr_gate_finish, useblit=True,
            props=dict(color="#d62728", linewidth=1.5, alpha=0.9),
            handle_props=dict(markersize=5, markerfacecolor="#d62728", markeredgecolor="#d62728"))
        self.dr_gate_btn.configure(text="Zeichnen abbrechen")
        self.dr_status_var.set("Gate zeichnen: Eckpunkte anklicken, mit Klick auf den ersten Punkt schließen. "
                               "Esc verwirft die Punkte, 'Zeichnen abbrechen' beendet.")

    def _dr_gate_stop(self, msg: str | None = None):
        if self._dr_selector is not None:
            try:
                self._dr_selector.disconnect_events()
                self._dr_selector.set_visible(False)
            except Exception:
                pass
            self._dr_selector = None
        self.dr_gate_btn.configure(text="Polygon-Gate zeichnen")
        if msg:
            self.dr_status_var.set(msg)
        self.dr_canvas.draw_idle()

    def _dr_gate_finish(self, verts):
        res = self._dr_result
        if res is None or len(verts) < 3:
            return
        # let matplotlib finish its click handling before the dialog opens
        self.after(10, lambda v=[list(map(float, p)) for p in verts]: self._dr_gate_name_and_store(v))

    def _dr_gate_name_and_store(self, verts):
        res = self._dr_result
        self._dr_gate_stop()
        if res is None:
            return
        existing = {g["name"] for g in res.gates}
        i = len(res.gates) + 1
        while f"Gate {i}" in existing:
            i += 1
        n_in = int(gate_mask(res.coords, verts).sum())
        name = simpledialog.askstring(
            "Gate benennen", f"{n_in:,} von {res.n_events:,} Events ({100 * n_in / max(res.n_events, 1):.1f} %) im Gate.\n"
                             "Name des Gates:", initialvalue=f"Gate {i}", parent=self)
        if not name or not name.strip():
            self.dr_status_var.set("Gate verworfen.")
            self._dr_draw()
            return
        name = name.strip()
        res.gates = [g for g in res.gates if g["name"] != name] + [{"name": name, "vertices": verts}]
        self._dr_save_current()
        self.dr_gate_var.set(name)
        self._dr_after_result_change(popsrc=POP_GATES)
        self.dr_status_var.set(f"Gate '{name}': {n_in:,} Events. Heatmap und Häufigkeiten zeigen jetzt die Gates "
                               "(Populationen: 'Gates (manuell)').")

    def _dr_gate_rename(self):
        res = self._dr_result
        old = self.dr_gate_var.get()
        if res is None or not old:
            return
        new = simpledialog.askstring("Gate umbenennen", "Neuer Name:", initialvalue=old, parent=self)
        if not new or not new.strip() or new.strip() == old:
            return
        new = new.strip()
        if any(g["name"] == new for g in res.gates):
            messagebox.showwarning("Name vergeben", f"Ein Gate '{new}' gibt es schon.")
            return
        for g in res.gates:
            if g["name"] == old:
                g["name"] = new
        self._dr_save_current()
        self.dr_gate_var.set(new)
        self._dr_after_result_change()

    def _dr_gate_delete(self):
        res = self._dr_result
        name = self.dr_gate_var.get()
        if res is None or not name or not messagebox.askyesno("Gate löschen", f"Gate '{name}' löschen?"):
            return
        res.gates = [g for g in res.gates if g["name"] != name]
        self._dr_save_current()
        self._dr_after_result_change()

    def _dr_draw_gates(self, axes):
        res = self._dr_result
        if res is None or not res.gates or not self.dr_show_gates_var.get():
            return
        from matplotlib.patches import Polygon

        for ax in axes:
            for i, g in enumerate(res.gates):
                v = np.asarray(g["vertices"], float)
                col = gate_color(i)
                ax.add_patch(Polygon(v, closed=True, fill=False, ec=col, lw=1.4))
                top = v[np.argmax(v[:, 1])]
                ax.annotate(g["name"], top, xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                            fontsize=8, color=col, fontweight="bold")

    # ================================================================ heatmap
    def _dr_current_pops(self, group: str | None = None):
        res = self._dr_result
        src = self.dr_popsrc_var.get() if hasattr(self, "dr_popsrc_var") else ""
        if res is None or not src:
            return None, []
        pops = populations(res, src)
        if group and group != ALL_GROUPS:
            gmask = res.event_groups() == group
            pops = [(n, m & gmask) for n, m in pops]
        return src, pops

    def _dr_pop_colors(self, src: str, names: list[str]) -> list[str]:
        if src == POP_GATES:
            return [gate_color(i) for i in range(len(names))]
        return [cluster_color(i) for i in range(len(names))]

    def _dr_empty_fig(self, fig, canvas, text):
        fig.clear()
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, text, ha="center", va="center", color="#555")
        canvas.draw_idle()

    def _dr_draw_heatmap(self):
        if not hasattr(self, "dr_hm_figure"):
            return
        fig = self.dr_hm_figure
        res = self._dr_result
        group = self.dr_hm_group_var.get()
        src, pops = self._dr_current_pops(group)
        if res is None or not pops:
            self._dr_empty_fig(fig, self.dr_hm_canvas,
                               "Noch keine Populationen.\nOben 'Clustern' klicken oder ein Polygon-Gate zeichnen.")
            return
        fig.clear()
        fig.set_layout_engine("constrained")
        names = [n for n, _ in pops]
        colors = self._dr_pop_colors(src, names)
        M, sizes = median_matrix(res.values, pops)
        scale = self.dr_hm_scale_var.get()
        S = scale_matrix(M, scale)
        n_base = res.n_events if group == ALL_GROUPS else int((res.event_groups() == group).sum())
        pct = 100.0 * sizes / max(n_base, 1)
        rows = np.arange(len(names))
        cols = np.arange(len(res.labels))
        valid = sizes > 0
        if self.dr_hm_rows_var.get() and valid.sum() >= 3:
            vr = np.flatnonzero(valid)
            rows = np.concatenate([vr[leaf_order(S[vr])], np.flatnonzero(~valid)])
        if self.dr_hm_cols_var.get() and len(cols) >= 3 and valid.sum() >= 2:
            cols = leaf_order(S[valid].T)
        S2 = S[np.ix_(rows, cols)]
        labels = [res.labels[j] for j in cols]

        gs = fig.add_gridspec(1, 3, width_ratios=[0.25, max(len(cols), 1), max(len(cols) * 0.22, 1.5)], wspace=0.02)
        ax_c = fig.add_subplot(gs[0, 0])
        ax = fig.add_subplot(gs[0, 1], sharey=ax_c)
        ax_b = fig.add_subplot(gs[0, 2], sharey=ax_c)
        from matplotlib.colors import to_rgba_array

        ax_c.imshow(to_rgba_array([colors[i] for i in rows])[:, None, :], aspect="auto")
        ax_c.set_xticks([])
        ax_c.set_yticks(range(len(rows)))
        ax_c.set_yticklabels([names[i] for i in rows], fontsize=8)
        if scale == HM_SCALE_Z:
            lim = float(np.nanmax(np.abs(S2))) if np.isfinite(S2).any() else 1.0
            im = ax.imshow(S2, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
        else:
            im = ax.imshow(S2, aspect="auto", cmap="viridis", interpolation="nearest")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=55, ha="right", rotation_mode="anchor", fontsize=8)
        ax.tick_params(axis="y", left=False, labelleft=False)
        if self.dr_hm_text_var.get() and S2.size <= 600:
            lo, hi = np.nanmin(S2), np.nanmax(S2)
            mid = (lo + hi) / 2
            for r in range(S2.shape[0]):
                for c in range(S2.shape[1]):
                    v = S2[r, c]
                    if np.isfinite(v):
                        dark = v > mid if scale != HM_SCALE_Z else abs(v) < lim * 0.5
                        ax.text(c, r, f"{v:.2f}" if scale != HM_SCALE_01 else f"{v:.1f}", ha="center",
                                va="center", fontsize=6.5, color="black" if dark else "white")
        ax_b.barh(range(len(rows)), pct[rows], color=[colors[i] for i in rows], height=0.8)
        ax_b.tick_params(axis="y", left=False, labelleft=False)
        ax_b.tick_params(axis="x", labelsize=7)
        ax_b.set_xlabel("% Events", fontsize=8)
        for r, i in enumerate(rows):
            ax_b.text(pct[i], r, f" {pct[i]:.1f}", va="center", fontsize=6.5)
        ax_b.set_xlim(0, max(float(pct.max()) * 1.35, 1.0))
        ax_b.spines[["top", "right"]].set_visible(False)
        cb = fig.colorbar(im, ax=[ax_c, ax, ax_b], orientation="horizontal", shrink=0.4, aspect=30, location="bottom")
        cb.set_label({HM_SCALE_01: "Median, 0–1 je Marker skaliert", HM_SCALE_Z: "Median, z-Score je Marker"}.get(
            scale, f"Median ({res.params.get('transform', 'transformiert')})"), fontsize=8)
        cb.ax.tick_params(labelsize=7)
        title = f"{res.name} — {src}" + ("" if group == ALL_GROUPS else f" — nur {group}")
        if src == POP_GATES:
            title += " (Gates können überlappen)"
        fig.suptitle(title, fontsize=9)
        self.dr_hm_canvas.draw_idle()

    def _dr_export_heatmap_csv(self):
        res = self._dr_result
        group = self.dr_hm_group_var.get()
        src, pops = self._dr_current_pops(group)
        if res is None or not pops:
            messagebox.showinfo("Keine Daten", "Es gibt noch keine Populationen (Clustering oder Gates).")
            return
        import pandas as pd

        M, sizes = median_matrix(res.values, pops)
        df = pd.DataFrame(M, columns=[f"Median {lab}" for lab in res.labels])
        df.insert(0, "Population", [n for n, _ in pops])
        df.insert(1, "Events", sizes)
        scale = self.dr_hm_scale_var.get()
        if scale != HM_SCALE_RAW:
            S = scale_matrix(M, scale)
            for j, lab in enumerate(res.labels):
                df[f"{scale} {lab}"] = S[:, j]
        self._dr_write_csv(df, f"{safe_name(res.name)}_{safe_name(src)}_heatmap.csv")

    def _dr_write_csv(self, df, initialfile: str):
        path = filedialog.asksaveasfilename(title="CSV exportieren", defaultextension=".csv",
                                            filetypes=[("CSV", "*.csv")], initialdir=self._ensure_exports_dir(),
                                            initialfile=initialfile)
        if not path:
            return
        try:
            df.to_csv(path, index=False, encoding="utf-8-sig")
        except PermissionError:
            messagebox.showerror("Datei gesperrt", f"Die Datei ist vermutlich noch geöffnet:\n{path}")
            return
        self.dr_status_var.set(f"Exportiert: {path}")

    # ================================================================ frequencies
    def _dr_draw_freq(self):
        if not hasattr(self, "dr_fq_figure"):
            return
        fig = self.dr_fq_figure
        res = self._dr_result
        src, pops = self._dr_current_pops()
        if res is None or not pops:
            self._dr_empty_fig(fig, self.dr_fq_canvas,
                               "Noch keine Populationen.\nOben 'Clustern' klicken oder ein Polygon-Gate zeichnen.")
            return
        fig.clear()
        fig.set_layout_engine("constrained")
        table = frequency_table(res, pops)
        names = [n for n, _ in pops]
        colors = self._dr_pop_colors(src, names)
        groups = self._dr_group_order(res)
        gcol = {g: default_color(i) for i, g in enumerate(groups)}
        ok = table["Events (Stichprobe)"].to_numpy() > 0
        pct = table[[f"{n} %" for n in names]].to_numpy(dtype=float)
        file_groups = np.asarray(res.groups, dtype=object)
        mode = self.dr_fq_mode_var.get()
        overlap = src == POP_GATES and len(pops) > 1 and (np.sum([m for _, m in pops], axis=0) > 1).any()

        if mode == FREQ_PER_POP:
            k = min(len(names), MAX_PANELS)
            ncols = int(math.ceil(math.sqrt(k * 1.4)))
            nrows = int(math.ceil(k / ncols))
            rng = np.random.default_rng(0)
            test = self.dr_fq_test_var.get()
            for pi in range(k):
                ax = fig.add_subplot(nrows, ncols, pi + 1)
                pvals = []
                for gi, g in enumerate(groups):
                    sel = ok & (file_groups == g)
                    vals = pct[sel, pi]
                    pvals.append(vals)
                    if len(vals):
                        ax.bar(gi, vals.mean(), width=0.65, color=gcol[g], alpha=0.35, lw=0)
                        ax.scatter(gi + rng.uniform(-0.15, 0.15, len(vals)), vals, s=12, color=gcol[g],
                                   edgecolor="black", lw=0.3, zorder=3)
                t = names[pi]
                if test:
                    p = self._dr_kruskal(pvals)
                    if p is not None:
                        t += f"  (p={p:.2g})"
                ax.set_title(t, fontsize=8)
                # population color as a thick top edge (light colors would be unreadable as title text)
                ax.spines["top"].set_visible(True)
                ax.spines["top"].set_color(colors[pi])
                ax.spines["top"].set_linewidth(4)
                ax.set_xticks(range(len(groups)))
                ax.set_xticklabels(groups if pi >= k - ncols else [""] * len(groups), rotation=45, ha="right",
                                   rotation_mode="anchor", fontsize=7)
                ax.tick_params(axis="y", labelsize=7)
                ax.set_ylim(bottom=0)
                ax.spines["right"].set_visible(False)
                if pi % ncols == 0:
                    ax.set_ylabel("% Events", fontsize=7)
            sub = f"{res.name} — {src}: Anteil je Datei (Punkte) und Mittel je Gruppe (Balken)"
            if len(names) > MAX_PANELS:
                sub += f" — erste {MAX_PANELS} von {len(names)} (alle im CSV)"
            fig.suptitle(sub, fontsize=9)
        else:
            ax = fig.add_subplot(111)
            if mode == FREQ_STACK_GROUP:
                rows = [pct[ok & (file_groups == g)].mean(axis=0) if (ok & (file_groups == g)).any()
                        else np.zeros(len(names)) for g in groups]
                xl = groups
            else:
                order = [i for g in groups for i in np.flatnonzero(file_groups == g)]
                rows = [pct[i] if ok[i] else np.zeros(len(names)) for i in order]
                xl = [os.path.splitext(os.path.basename(res.files[i]))[0] for i in order]
            data = np.asarray(rows)
            bottom = np.zeros(len(xl))
            for pi, n in enumerate(names):
                ax.bar(range(len(xl)), data[:, pi], bottom=bottom, color=colors[pi], label=n, width=0.8, lw=0)
                bottom += data[:, pi]
            ax.set_xticks(range(len(xl)))
            ax.set_xticklabels(xl, rotation=60 if mode == FREQ_STACK_FILE else 30, ha="right",
                               rotation_mode="anchor", fontsize=7 if mode == FREQ_STACK_FILE else 8)
            if mode == FREQ_STACK_FILE:
                for lab, i in zip(ax.get_xticklabels(), order):
                    lab.set_color(gcol[res.groups[i]])
            ax.set_ylabel("% Events", fontsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False,
                      ncol=1 if len(names) <= 25 else 2)
            fig.suptitle(f"{res.name} — {src}" + ("  (Gates überlappen — Summe kann > 100 % sein)" if overlap else ""),
                         fontsize=9)
        self.dr_fq_canvas.draw_idle()

    @staticmethod
    def _dr_kruskal(samples: list[np.ndarray]) -> float | None:
        groups = [s for s in samples if len(s) >= 2]
        if len(groups) < 2:
            return None
        allv = np.concatenate(groups)
        if np.ptp(allv) == 0:
            return None
        from scipy.stats import kruskal

        try:
            return float(kruskal(*groups).pvalue)
        except ValueError:
            return None

    def _dr_export_freq_csv(self):
        res = self._dr_result
        src, pops = self._dr_current_pops()
        if res is None or not pops:
            messagebox.showinfo("Keine Daten", "Es gibt noch keine Populationen (Clustering oder Gates).")
            return
        self._dr_write_csv(frequency_table(res, pops), f"{safe_name(res.name)}_{safe_name(src)}_haeufigkeiten.csv")
