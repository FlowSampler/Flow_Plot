"""QC tab: flowAI-like automatic cleaning of the acquisition over time."""
from __future__ import annotations

import json
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from gating import GateSet, GateStep, load_all_gate_sets, save_gate_set
from groups import rel_key
from qc_clean import (
    QC_CHANNEL,
    QC_DIR,
    QC_GATE_NAME,
    QcSettings,
    default_qc_channels,
    delete_qc,
    load_qc,
    run_qc,
    save_qc,
)

QC_SETTINGS_FILE = "settings.json"
_COLORS = {"rate": "#d62728", "signal": "#ff7f0e", "composition": "#9467bd"}


class QcTabMixin:
    """Running the QC per file / for all files, storing the result and
    exposing it as channel 'QC' + gate-set 'QC Good Events'."""

    # ---- data side (used by DataAccessMixin._get_data) ----
    def _qc_dir(self) -> str:
        return os.path.join(self.input_dir, QC_DIR)

    def _qc_good_mask(self, path: str, n_events: int) -> np.ndarray | None:
        cache = self.__dict__.setdefault("_qc_cache", {})
        if path not in cache:
            res = load_qc(self._qc_dir(), rel_key(path, self.input_dir)) if self.input_dir else None
            if res is not None and res.n_events != n_events:
                print(f"QC-Ergebnis für {os.path.basename(path)} passt nicht (Events {res.n_events} ≠ {n_events}) "
                      "— ignoriert, bitte QC neu berechnen.")
                res = None
            cache[path] = None if res is None else res.good
        return cache[path]

    def _qc_reset_cache(self):
        self.__dict__["_qc_cache"] = {}

    # ---- settings ----
    def _qc_load_settings(self) -> QcSettings:
        try:
            with open(os.path.join(self._qc_dir(), QC_SETTINGS_FILE), "r", encoding="utf-8") as fh:
                return QcSettings.from_dict(json.load(fh))
        except (OSError, ValueError):
            return QcSettings()

    def _qc_save_settings(self, s: QcSettings):
        try:
            os.makedirs(self._qc_dir(), exist_ok=True)
            with open(os.path.join(self._qc_dir(), QC_SETTINGS_FILE), "w", encoding="utf-8") as fh:
                from dataclasses import asdict

                json.dump(asdict(s), fh, indent=2)
        except OSError:
            pass

    # ---- UI ----
    def _build_qc_tab(self, parent):
        self._qc_result = None
        self._qc_channels: list[str] = []
        ttk.Label(
            parent, foreground="#555", wraplength=1150, justify="left",
            text="Automatische Qualitätskontrolle über die Messzeit, nach dem Prinzip von flowAI / flowClean "
                 "(eigene Python-Umsetzung, Ergebnisse nicht identisch mit den R-Paketen). Die Messung wird in Zeit-Bins "
                 "geteilt; entfernt werden Bins mit auffälliger Flussrate (Verstopfung, Luftblase), Abschnitte, in "
                 "denen sich das Signal sprunghaft verschiebt, sowie gesättigte Events am Ende des Messbereichs. "
                 "Ergebnis: neuer Kanal 'QC' (1 = gut, 0 = entfernt) und das Gate-Set 'QC Good Events' für alle "
                 "Dateien — als oberstes Gate nutzbar, z.B. als Population im Tab 'Dimensionsreduktion'. "
                 "Die QC rechnet auf den Rohdaten (unkompensiert).",
        ).pack(anchor="w", padx=6, pady=(6, 2))

        top = ttk.Frame(parent)
        top.pack(fill="x", padx=4, pady=4)

        checks = ttk.LabelFrame(top, text="Prüfungen")
        checks.pack(side="left", fill="y", padx=(0, 6))
        s = self._qc_load_settings() if self.input_dir else QcSettings()
        self.qc_rate_var = tk.BooleanVar(value=s.check_rate)
        self.qc_signal_var = tk.BooleanVar(value=s.check_signal)
        self.qc_range_var = tk.BooleanVar(value=s.check_range)
        self.qc_comp_var = tk.BooleanVar(value=s.check_composition)
        ttk.Checkbutton(checks, text="Flussrate (Events pro Zeit)", variable=self.qc_rate_var).pack(anchor="w")
        ttk.Checkbutton(checks, text="Signalstabilität (Changepoint pro Kanal)", variable=self.qc_signal_var).pack(
            anchor="w")
        ttk.Checkbutton(checks, text="Messbereich (gesättigte Events)", variable=self.qc_range_var).pack(anchor="w")
        ttk.Checkbutton(checks, text="Zusammensetzung (flowClean-Prinzip)", variable=self.qc_comp_var).pack(anchor="w")

        params = ttk.LabelFrame(top, text="Parameter")
        params.pack(side="left", fill="y", padx=6)
        self.qc_bins_var = tk.StringVar(value=str(s.n_bins or ""))
        self.qc_ratez_var = tk.StringVar(value=f"{s.rate_z:g}")
        self.qc_pen_var = tk.StringVar(value=f"{s.penalty:g}")
        self.qc_shift_var = tk.StringVar(value=f"{s.min_shift:g}")
        self.qc_cof_var = tk.StringVar(value=f"{s.cofactor:g}")
        rows = [
            ("Zeit-Bins (leer = auto):", self.qc_bins_var, "auto ≈ 1 Bin pro 1000 Events (20–500)"),
            ("Flussrate: Schwelle (robuster z):", self.qc_ratez_var, "größer = toleranter"),
            ("Changepoint-Strafe:", self.qc_pen_var, "größer = weniger Sprünge erkannt"),
            ("Min. Verschiebung (× Streuung):", self.qc_shift_var, "kleinere Sprünge werden ignoriert"),
            ("arcsinh-Kofaktor:", self.qc_cof_var, "für die Signalprüfung"),
        ]
        for r, (label, var, hint) in enumerate(rows):
            ttk.Label(params, text=label).grid(row=r, column=0, sticky="w", padx=4)
            ttk.Entry(params, textvariable=var, width=7).grid(row=r, column=1, sticky="w", padx=4, pady=1)
            ttk.Label(params, text=hint, foreground="#777").grid(row=r, column=2, sticky="w", padx=4)

        chf = ttk.LabelFrame(top, text="Kanäle (keiner markiert = alle)")
        chf.pack(side="left", fill="y", padx=6)
        self.qc_channel_lb = tk.Listbox(chf, selectmode="extended", exportselection=False, height=6, width=26)
        sb = ttk.Scrollbar(chf, orient="vertical", command=self.qc_channel_lb.yview)
        self.qc_channel_lb.configure(yscrollcommand=sb.set)
        self.qc_channel_lb.pack(side="left", fill="y", padx=(4, 0), pady=4)
        sb.pack(side="left", fill="y", pady=4)
        self._qc_saved_channels = list(s.channels)

        run = ttk.Frame(top)
        run.pack(side="left", fill="y", padx=6)
        ttk.Button(run, text="Aktuelle Datei prüfen", command=self._qc_run_current).pack(fill="x", pady=2)
        ttk.Button(run, text="Alle Dateien prüfen", command=self._qc_run_all).pack(fill="x", pady=2)
        ttk.Button(run, text="Übersicht exportieren (CSV)...", command=self._qc_export).pack(fill="x", pady=2)
        ttk.Button(run, text="QC-Ergebnisse löschen...", command=self._qc_delete_all).pack(fill="x", pady=(10, 2))
        self.qc_status_var = tk.StringVar(value="")
        ttk.Label(parent, textvariable=self.qc_status_var, foreground="#555").pack(anchor="w", padx=8)

        body = ttk.PanedWindow(parent, orient="horizontal")
        body.pack(fill="both", expand=True, padx=4, pady=4)

        plot_frame = ttk.Frame(body)
        body.add(plot_frame, weight=3)
        bar = ttk.Frame(plot_frame)
        bar.pack(fill="x")
        ttk.Label(bar, text="Signal anzeigen für Kanal:").pack(side="left")
        self.qc_show_var = tk.StringVar()
        self.qc_show_combo = ttk.Combobox(bar, textvariable=self.qc_show_var, state="readonly", width=22)
        self.qc_show_combo.pack(side="left", padx=4)
        self.qc_show_combo.bind("<<ComboboxSelected>>", lambda e: self._draw_qc())
        ttk.Button(bar, text="Plot exportieren...", command=lambda: self._open_plot_export(
            self.qc_figure, self.qc_canvas, suffix="QC", status_var=self.qc_status_var)).pack(side="right")
        self.qc_figure = Figure(figsize=(7, 5))
        self.qc_canvas = FigureCanvasTkAgg(self.qc_figure, master=plot_frame)
        self.qc_canvas.get_tk_widget().pack(fill="both", expand=True)

        table_frame = ttk.Frame(body)
        body.add(table_frame, weight=2)
        cols = ("Datei", "Events", "% entfernt", "Bins Flussrate", "Bins Signal", "Bins Zusammensetzung",
                "Events Messbereich")
        self.qc_table = ttk.Treeview(table_frame, columns=cols, show="headings", selectmode="browse")
        for c in cols:
            self.qc_table.heading(c, text=c)
            self.qc_table.column(c, width=220 if c == "Datei" else 80, anchor="w" if c == "Datei" else "e",
                                 stretch=c == "Datei")
        ty = ttk.Scrollbar(table_frame, orient="vertical", command=self.qc_table.yview)
        self.qc_table.configure(yscrollcommand=ty.set)
        self.qc_table.pack(side="left", fill="both", expand=True)
        ty.pack(side="left", fill="y")
        self.qc_table.bind("<<TreeviewSelect>>", self._qc_on_table_select)

    def _qc_on_experiment_loaded(self):
        if not hasattr(self, "qc_table"):
            return
        s = self._qc_load_settings()
        self.qc_rate_var.set(s.check_rate)
        self.qc_signal_var.set(s.check_signal)
        self.qc_range_var.set(s.check_range)
        self.qc_comp_var.set(s.check_composition)
        self.qc_bins_var.set(str(s.n_bins or ""))
        self.qc_ratez_var.set(f"{s.rate_z:g}")
        self.qc_pen_var.set(f"{s.penalty:g}")
        self.qc_shift_var.set(f"{s.min_shift:g}")
        self.qc_cof_var.set(f"{s.cofactor:g}")
        self._qc_saved_channels = list(s.channels)
        self._qc_channels = []
        self._qc_result = None
        self._qc_refresh_table()

    def _refresh_qc_channels(self, channels: list[str]):
        if not hasattr(self, "qc_channel_lb"):
            return
        channels = default_qc_channels(channels)
        if channels == self._qc_channels:
            return
        selected = {self._qc_channels[i] for i in self.qc_channel_lb.curselection()} or set(self._qc_saved_channels)
        self._qc_channels = channels
        self.qc_channel_lb.delete(0, "end")
        for i, ch in enumerate(channels):
            self.qc_channel_lb.insert("end", ch)
            if ch in selected:
                self.qc_channel_lb.selection_set(i)

    def _qc_settings_from_ui(self) -> QcSettings | None:
        try:
            bins = int(self.qc_bins_var.get()) if self.qc_bins_var.get().strip() else 0
            s = QcSettings(
                check_rate=self.qc_rate_var.get(), check_signal=self.qc_signal_var.get(),
                check_range=self.qc_range_var.get(), check_composition=self.qc_comp_var.get(),
                n_bins=max(bins, 0), rate_z=float(self.qc_ratez_var.get()), penalty=float(self.qc_pen_var.get()),
                min_shift=float(self.qc_shift_var.get()), cofactor=float(self.qc_cof_var.get()),
                channels=[self._qc_channels[i] for i in self.qc_channel_lb.curselection()],
            )
        except ValueError:
            messagebox.showwarning("Ungültige Eingabe", "Die QC-Parameter müssen Zahlen sein.")
            return None
        return s

    def _qc_run_paths(self, paths: list[str]) -> list[str]:
        s = self._qc_settings_from_ui()
        if s is None:
            return []
        self._qc_save_settings(s)
        self._qc_saved_channels = list(s.channels)
        notes = []
        self.config(cursor="watch")
        try:
            for i, p in enumerate(paths):
                self.qc_status_var.set(f"QC {i + 1}/{len(paths)}: {os.path.basename(p)} ...")
                self.update_idletasks()
                raw = self._get_raw_data(p)
                df = raw.df.drop(columns=[QC_CHANNEL], errors="ignore")
                res = run_qc(df, raw.filename, s, raw.channel_ranges)
                save_qc(res, self._qc_dir(), rel_key(p, self.input_dir))
                if res.messages:
                    notes.append(f"{raw.filename}: {' '.join(res.messages)}")
                if p == self.current_path:
                    self._qc_result = res
        except Exception as exc:
            messagebox.showerror("QC fehlgeschlagen", f"{type(exc).__name__}: {exc}")
        finally:
            self.config(cursor="")
        self._qc_ensure_gate_set()
        self._qc_reset_cache()
        self._invalidate_compensated_data()  # adds/updates the 'QC' channel everywhere + redraws
        self._qc_refresh_table()
        return notes

    def _qc_run_current(self):
        if not self.current_path:
            return
        notes = self._qc_run_paths([self.current_path])
        res = self._qc_result
        if res is not None:
            self.qc_status_var.set(
                f"{res.filename}: {res.pct_removed:.2f} % der Events entfernt ({res.n_events - res.n_good:,} von "
                f"{res.n_events:,}). " + " ".join(notes))
        self._draw_qc()

    def _qc_run_all(self):
        if not self.fcs_paths:
            return
        notes = self._qc_run_paths(list(self.fcs_paths))
        self.qc_status_var.set(f"QC für {len(self.fcs_paths)} Datei(en) berechnet und gespeichert in '{self._qc_dir()}'.")
        if notes:
            messagebox.showwarning("Hinweise zur QC", "\n".join(notes[:25]))
        self._draw_qc()

    def _qc_ensure_gate_set(self):
        """Gate-set 'QC Good Events' (QC >= 0.5, all files) — created once."""
        if any(gs.name == QC_GATE_NAME for gs in self.existing_gate_sets):
            return
        gs = GateSet(QC_GATE_NAME, {"type": "all"},
                     [GateStep(QC_CHANNEL, "", shape="range", params={"min": 0.5, "max": None})])
        try:
            save_gate_set(gs, self.gates_dir)
        except OSError as exc:
            messagebox.showwarning("Gate-Set nicht gespeichert", str(exc))
            return
        self.existing_gate_sets = load_all_gate_sets(self.gates_dir)
        self._refresh_existing_listbox()

    def _qc_delete_all(self):
        if not messagebox.askyesno(
                "QC-Ergebnisse löschen",
                "Alle gespeicherten QC-Ergebnisse dieses Experiments löschen? Der Kanal 'QC' verschwindet dann aus "
                "allen Dateien (das Gate-Set 'QC Good Events' bleibt bestehen und ergibt dann leere Populationen)."):
            return
        for p in self.fcs_paths:
            delete_qc(self._qc_dir(), rel_key(p, self.input_dir))
        self._qc_result = None
        self._qc_reset_cache()
        self._invalidate_compensated_data()
        self._qc_refresh_table()
        self._draw_qc()

    def _qc_refresh_table(self):
        if not hasattr(self, "qc_table"):
            return
        self.qc_table.delete(*self.qc_table.get_children())
        self._qc_rows = []
        for i, p in enumerate(self.fcs_paths):
            res = load_qc(self._qc_dir(), rel_key(p, self.input_dir)) if self.input_dir else None
            if res is None:
                continue
            s = res.summary()
            self._qc_rows.append(s)
            self.qc_table.insert("", "end", iid=str(i), values=(
                os.path.relpath(p, self.input_dir), f"{s['Events']:,}", f"{s['% entfernt']:.2f}",
                s["Bins Flussrate"], s["Bins Signal"], s["Bins Zusammensetzung"], s["Events Messbereich"]))

    def _qc_on_table_select(self, _e=None):
        sel = self.qc_table.selection()
        if not sel:
            return
        idx = int(sel[0])
        if idx < len(self.fcs_paths) and self.fcs_paths[idx] != self.current_path:
            self._select_file_index(idx)

    def _qc_export(self):
        self._qc_refresh_table()
        if not getattr(self, "_qc_rows", None):
            messagebox.showinfo("Keine Ergebnisse", "Es wurde noch keine QC berechnet.")
            return
        path = filedialog.asksaveasfilename(
            title="QC-Übersicht speichern", defaultextension=".csv", filetypes=[("CSV", "*.csv")],
            initialdir=self._ensure_exports_dir(), initialfile="qc_uebersicht.csv")
        if not path:
            return
        try:
            pd.DataFrame(self._qc_rows).to_csv(path, index=False, encoding="utf-8-sig")
        except PermissionError:
            messagebox.showerror("Datei gesperrt", f"Die Datei ist vermutlich noch geöffnet:\n{path}")
            return
        self.qc_status_var.set(f"QC-Übersicht gespeichert: {path}")

    def _redraw_qc(self):
        if not self.current_path or not hasattr(self, "qc_figure"):
            return
        self._qc_result = load_qc(self._qc_dir(), rel_key(self.current_path, self.input_dir))
        if not self.qc_table.get_children():
            self._qc_refresh_table()
        if self.qc_table.exists(str(self.fcs_paths.index(self.current_path))):
            self.qc_table.selection_set(str(self.fcs_paths.index(self.current_path)))
        self._draw_qc()

    def _draw_qc(self):
        fig = self.qc_figure
        fig.clear()
        res = self._qc_result
        if res is None or (self.current_path and res.filename != os.path.basename(self.current_path)):
            ax = fig.add_subplot(111)
            ax.axis("off")
            ax.text(0.5, 0.5, "Für diese Datei wurde noch keine QC berechnet.\n'Aktuelle Datei prüfen' oder "
                              "'Alle Dateien prüfen' klicken.", ha="center", va="center", color="#555")
            self.qc_canvas.draw_idle()
            return
        chans = list(res.medians)
        self.qc_show_combo["values"] = chans
        if chans and self.qc_show_var.get() not in chans:
            self.qc_show_var.set(chans[0])
        edges = res.bin_edges
        centers = (edges[:-1] + edges[1:]) / 2
        width = edges[1] - edges[0] if len(edges) > 1 else 1.0

        def shade(ax):
            for key, bad in (("rate", res.bad_rate), ("signal", res.bad_signal), ("composition", res.bad_composition)):
                for b in np.flatnonzero(bad):
                    ax.axvspan(edges[b], edges[b + 1], color=_COLORS[key], alpha=0.18, lw=0)

        ax1 = fig.add_subplot(211)
        ax1.bar(centers, res.bin_counts, width=width, color="#4c72b0", alpha=0.8)
        shade(ax1)
        ax1.set_ylabel("Events pro Bin")
        ax1.set_title(f"{res.filename}\n{res.pct_removed:.2f} % entfernt "
                      f"({res.n_events - res.n_good:,} von {res.n_events:,} Events)", fontsize=9)
        ax2 = fig.add_subplot(212, sharex=ax1)
        ch = self.qc_show_var.get()
        if ch in res.medians:
            med = res.medians[ch]
            ax2.plot(centers, med, color="#333", lw=1)
            for s, e in res.segments.get(ch, []):
                seg = med[s:e]
                if np.isfinite(seg).any():
                    ax2.hlines(np.nanmedian(seg), edges[s], edges[min(e, len(edges) - 1)], colors="#2ca02c", lw=2)
            ax2.set_ylabel(f"Median {ch}\n(arcsinh)")
        else:
            ax2.text(0.5, 0.5, "Signalprüfung nicht berechnet", transform=ax2.transAxes, ha="center", color="#777")
        shade(ax2)
        ax2.set_xlabel(f"Zeit ({res.time_channel or 'Kanal'})")
        from matplotlib.patches import Patch

        handles = [Patch(color=_COLORS["rate"], alpha=0.35, label="Flussrate"),
                   Patch(color=_COLORS["signal"], alpha=0.35, label="Signal"),
                   Patch(color=_COLORS["composition"], alpha=0.35, label="Zusammensetzung")]
        ax1.legend(handles=handles, fontsize=8, loc="upper right")
        if res.bad_range_events:
            ax2.text(0.01, 0.02, f"+ {res.bad_range_events:,} gesättigte Events entfernt", transform=ax2.transAxes,
                     fontsize=8, color="#555")
        fig.tight_layout()
        self.qc_canvas.draw_idle()
