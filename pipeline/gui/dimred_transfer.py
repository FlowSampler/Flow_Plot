"""Transfer clusters / embedding gates from the sample to ALL events.

Clustering and gates on an embedding only cover the sampled events. Here
every event of the pre-gate population gets the label of its k nearest
sampled events (majority vote, in the same transformed marker space the
embedding used); sampled events keep their own label. The result is stored
per file as an extra channel

    'DR <result> | <clustering>'   value 1..k = cluster, 0 = not in the pre-gate
    'DR <result> | Gate <gate>'    value 1 = in the gate, 0 = not

in '<experiment>/embeddings/labels/', listed in 'embeddings/transfers.json'.
_get_data appends these channels like the QC channel, and range gate-sets
(one per cluster / gate) make them available as populations in every tab
(statistics, kinetics, overlay, panel export, gating preview).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

from clustering import KnnTransfer, gate_mask, vote_labels, vote_member
from dimred import EMBEDDINGS_DIR, transform_values
from gating import GateSet, GateStep, load_all_gate_sets, safe_file_stem, save_gate_set
from groups import rel_key
from gui.constants import GATE_SOURCE_NONE

LABEL_CHANNEL_PREFIX = "DR "
TRANSFERS_FILE = "transfers.json"
LABELS_DIR = "labels"
DEFAULT_K = 15


def _stem(text: str) -> str:
    s = safe_file_stem(text)
    if len(s) > 80:  # keep paths short on Windows
        s = s[:60] + "_" + hashlib.md5(text.encode("utf-8")).hexdigest()[:10]
    return s


def cluster_channel(result: str, clustering: str) -> str:
    return f"{LABEL_CHANNEL_PREFIX}{result} | {clustering}"


def gate_channel(result: str, gate: str) -> str:
    return f"{LABEL_CHANNEL_PREFIX}{result} | Gate {gate}"


class DimRedTransferMixin:
    """Applies clusters/gates of an embedding to all events of the files."""

    # ================================================================ data side
    def _dr_labels_root(self) -> str:
        return os.path.join(self.input_dir, EMBEDDINGS_DIR, LABELS_DIR)

    def _dr_transfers(self) -> list[dict]:
        """Registry of transferred channels (loaded lazily per experiment folder)."""
        state = self.__dict__.get("_dr_tr_state")
        if state is None or state[0] != self.input_dir:
            entries = []
            if self.input_dir:
                try:
                    with open(os.path.join(self.input_dir, EMBEDDINGS_DIR, TRANSFERS_FILE), "r",
                              encoding="utf-8") as fh:
                        entries = list(json.load(fh).get("transfers", []))
                except (OSError, ValueError, AttributeError):
                    entries = []
            state = (self.input_dir, entries)
            self.__dict__["_dr_tr_state"] = state
            self.__dict__["_dr_label_cache"] = {}
        return state[1]

    def _dr_save_transfers(self, entries: list[dict]):
        d = os.path.join(self.input_dir, EMBEDDINGS_DIR)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, TRANSFERS_FILE), "w", encoding="utf-8") as fh:
            json.dump({"transfers": entries}, fh, indent=2, ensure_ascii=False)
        self.__dict__["_dr_tr_state"] = (self.input_dir, entries)
        self.__dict__["_dr_label_cache"] = {}

    def _dr_reset_transfers(self):
        self.__dict__.pop("_dr_tr_state", None)
        self.__dict__["_dr_label_cache"] = {}

    def _dr_label_columns(self, path: str, n_events: int) -> dict[str, np.ndarray]:
        """Transferred label channels of one file (for _get_data)."""
        if not self.input_dir:
            return {}
        entries = self._dr_transfers()
        if not entries:
            return {}
        cache = self.__dict__.setdefault("_dr_label_cache", {})
        key = _stem(rel_key(path, self.input_dir))
        out = {}
        for t in entries:
            ck = (t["channel"], path)
            if ck not in cache:
                arr = None
                f = os.path.join(self._dr_labels_root(), t["dir"], key + ".npy")
                if os.path.isfile(f):
                    try:
                        arr = np.load(f, allow_pickle=False)
                    except (OSError, ValueError):
                        arr = None
                    if arr is not None and len(arr) != n_events:
                        print(f"{t['channel']}: {os.path.basename(path)} passt nicht (Events {len(arr)} ≠ "
                              f"{n_events}) — ignoriert, bitte neu übertragen.")
                        arr = None
                cache[ck] = arr
            if cache[ck] is not None:
                out[t["channel"]] = cache[ck].astype(float)
        return out

    # ================================================================ computation
    def _dr_ref_scaler(self, res):
        if not res.params.get("zscore"):
            return None
        mu = np.nanmean(res.values, axis=0)
        sd = np.nanstd(res.values, axis=0)
        sd[sd == 0] = 1.0
        return mu, sd

    def _dr_features(self, res, fcs, idx: np.ndarray, scaler) -> np.ndarray:
        ranges = fcs.channel_ranges or {}
        cols = [transform_values(fcs.df[ch].to_numpy(dtype=float)[idx], res.params.get("transform"),
                                 float(res.params.get("cofactor", 150.0)), ranges.get(ch)) for ch in res.channels]
        X = np.column_stack(cols) if cols else np.empty((len(idx), 0))
        if scaler is not None:
            X = (X - scaler[0]) / scaler[1]
        return X

    def _dr_transfer_items(self, res) -> list[dict]:
        """Everything of the result that can be transferred."""
        items = []
        for cl in res.clusterings:
            items.append({"kind": "cluster", "source": cl["name"], "names": list(cl["names"]),
                          "channel": cluster_channel(res.name, cl["name"]), "target": cl["labels"],
                          "label": f"Clustering: {cl['name']}  ({len(cl['names'])} Cluster)"})
        for g in res.gates:
            items.append({"kind": "gate", "source": g["name"], "names": [g["name"]],
                          "channel": gate_channel(res.name, g["name"]), "target": gate_mask(res.coords, g["vertices"]),
                          "label": f"Gate: {g['name']}"})
        return items

    def _dr_gate_set_names(self, res, item: dict) -> list[str]:
        if item["kind"] == "gate":
            return [f"{res.name} | Gate {item['source']}"]
        return [f"{res.name} | {item['source']} | {nm}" for nm in item["names"]]

    def _dr_run_transfer(self, items: list[dict], k: int, make_gate_sets: bool, other_files: bool, report
                         ) -> str:
        res = self._dr_result
        scaler = self._dr_ref_scaler(res)
        ref_X = res.values.astype(float)
        if scaler is not None:
            ref_X = (ref_X - scaler[0]) / scaler[1]
        ref_ok = np.isfinite(ref_X).all(axis=1)
        report("Nachbar-Suche vorbereiten ...")
        kt = KnnTransfer(ref_X[ref_ok], k)
        ref_pos = np.flatnonzero(ref_ok)          # kNN index -> event in the result
        # leave-one-out agreement on the sample itself (how well the vote reproduces the labels)
        self_nbr = kt.self_neighbors()
        agreement = {}
        for it in items:
            tgt = np.asarray(it["target"])[ref_pos]
            pred = vote_labels(tgt.astype(np.int32), self_nbr) if it["kind"] == "cluster" else vote_member(tgt, self_nbr)
            agreement[it["channel"]] = float(np.mean(pred == tgt)) * 100.0

        by_key = {rel_key(p, self.input_dir): p for p in self.fcs_paths}
        jobs = [(fi, by_key[f]) for fi, f in enumerate(res.files) if f in by_key]
        missing = [f for f in res.files if f not in by_key]
        if other_files:
            done = {p for _, p in jobs}
            jobs += [(None, p) for p in self.fcs_paths if p not in done]
        population = res.params.get("population", GATE_SOURCE_NONE)
        qc_only = bool(res.params.get("qc_only", False))

        root = self._dr_labels_root()
        for it in items:  # fresh folder per channel: no stale files from an earlier transfer
            d = os.path.join(root, _stem(it["channel"]))
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d, exist_ok=True)

        notes, n_files, n_events = [], 0, 0
        counts = {it["channel"]: None for it in items}
        for j, (fi, p) in enumerate(jobs):
            report(f"Datei {j + 1}/{len(jobs)}: {os.path.basename(p)} ...")
            idx, err = self._dr_population_indices(p, res.channels, source=population, qc_only=qc_only)
            if err:
                notes.append(err)
                continue
            fcs = self._get_data(p)
            n = len(fcs.df)
            X = self._dr_features(res, fcs, idx, scaler)
            ok = np.isfinite(X).all(axis=1)
            q_idx = idx[ok]
            outs = {it["channel"]: np.zeros(n, dtype=np.int16) for it in items}
            Xq = X[ok]
            for s in range(0, len(Xq), 200_000):
                nbr = ref_pos[kt.neighbors(Xq[s:s + 200_000])]
                rows = q_idx[s:s + 200_000]
                for it in items:
                    tgt = np.asarray(it["target"])
                    if it["kind"] == "cluster":
                        outs[it["channel"]][rows] = vote_labels(tgt.astype(np.int32), nbr) + 1
                    else:
                        outs[it["channel"]][rows] = vote_member(tgt, nbr)
            if fi is not None:  # sampled events keep their own label
                sel = res.file_idx == fi
                ev = res.event_idx[sel]
                ev_ok = ev < n
                for it in items:
                    tgt = np.asarray(it["target"])[sel][ev_ok]
                    outs[it["channel"]][ev[ev_ok]] = tgt + 1 if it["kind"] == "cluster" else tgt
            key = _stem(rel_key(p, self.input_dir))
            for it in items:
                arr = outs[it["channel"]]
                np.save(os.path.join(root, _stem(it["channel"]), key + ".npy"), arr)
                c = np.bincount(arr, minlength=len(it["names"]) + 1)
                counts[it["channel"]] = c if counts[it["channel"]] is None else counts[it["channel"]] + c
            n_files += 1
            n_events += len(idx)

        # registry + gate-sets
        entries = [t for t in self._dr_transfers() if t["channel"] not in {it["channel"] for it in items}]
        old = {t["channel"]: t for t in self._dr_transfers()}
        created = []
        for it in items:
            gs_names = self._dr_gate_set_names(res, it) if make_gate_sets else []
            stale = set(old.get(it["channel"], {}).get("gate_sets", [])) - set(gs_names)
            self._dr_delete_gate_sets(stale)
            for i, gs_name in enumerate(gs_names):
                params = {"min": i + 0.5, "max": i + 1.5} if it["kind"] == "cluster" else {"min": 0.5, "max": None}
                save_gate_set(GateSet(gs_name, {"type": "all"},
                                      [GateStep(it["channel"], "", shape="range", params=params)]), self.gates_dir)
                created.append(gs_name)
            entries.append({
                "channel": it["channel"], "dir": _stem(it["channel"]), "result": res.name, "kind": it["kind"],
                "source": it["source"], "names": it["names"], "gate_sets": gs_names, "k": kt.k,
                "population": population, "qc_only": qc_only, "files": n_files,
                "agreement_pct": round(agreement[it["channel"]], 2), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
        self._dr_save_transfers(entries)
        self.existing_gate_sets = load_all_gate_sets(self.gates_dir)
        self._refresh_existing_listbox()
        self._invalidate_compensated_data()  # the new channels appear in every tab

        lines = [f"{n_files} Datei(en), {n_events:,} Events der Population '{population}'"
                 + (" (nur QC-gute)" if qc_only else "") + f" übertragen (k = {kt.k} Nachbarn)."]
        for it in items:
            c = counts[it["channel"]]
            if it["kind"] == "cluster" and c is not None:
                tot = max(int(c[1:].sum()), 1)
                top = ", ".join(f"{nm} {100 * c[i + 1] / tot:.1f} %" for i, nm in enumerate(it["names"][:6]))
                more = " …" if len(it["names"]) > 6 else ""
                lines.append(f"• {it['source']}: Kontrolle {agreement[it['channel']]:.1f} % übereinstimmend; {top}{more}")
            elif c is not None:
                lines.append(f"• Gate {it['source']}: Kontrolle {agreement[it['channel']]:.1f} % übereinstimmend; "
                             f"{int(c[1]):,} Events im Gate")
        if created:
            lines.append(f"{len(created)} Gate-Set(s) angelegt (Scope: alle Dateien), z.B. '{created[0]}'.")
        if missing:
            lines.append(f"{len(missing)} Datei(en) des Ergebnisses nicht mehr im Experiment: {', '.join(missing[:5])}")
        if notes:
            lines.append("Übersprungen: " + "; ".join(notes[:8]) + (" …" if len(notes) > 8 else ""))
        return "\n".join(lines)

    def _dr_delete_gate_sets(self, names):
        names = set(names)
        if not names:
            return
        for gs in list(self.existing_gate_sets):
            if gs.name in names and gs.scope.get("type") == "all" and gs.source_path:
                try:
                    os.remove(gs.source_path)
                except OSError:
                    pass

    def _dr_remove_transfer(self, channel: str):
        entries = self._dr_transfers()
        entry = next((t for t in entries if t["channel"] == channel), None)
        if entry is None:
            return
        self._dr_delete_gate_sets(entry.get("gate_sets", []))
        shutil.rmtree(os.path.join(self._dr_labels_root(), entry["dir"]), ignore_errors=True)
        self._dr_save_transfers([t for t in entries if t["channel"] != channel])
        self.existing_gate_sets = load_all_gate_sets(self.gates_dir)
        self._refresh_existing_listbox()
        self._invalidate_compensated_data()

    # ================================================================ dialog
    def _dr_transfer_dialog(self):
        res = self._dr_result
        if res is None:
            messagebox.showinfo("Kein Ergebnis", "Bitte zuerst eine Einbettung berechnen oder laden.")
            return
        top = tk.Toplevel(self)
        top.title(f"Auf alle Events übertragen — {res.name}")
        top.transient(self.winfo_toplevel())
        ttk.Label(top, wraplength=520, justify="left", text=(
            "Cluster und Gates gelten bisher nur für die Stichprobe dieser Einbettung. Hier bekommt jedes Event der "
            f"Vorgate-Population ('{res.params.get('population', GATE_SOURCE_NONE)}'"
            + (", nur QC-gute" if res.params.get("qc_only") else "") +
            ") das Label seiner k nächsten Stichproben-Events (Mehrheit, in denselben transformierten Markern wie "
            "die Einbettung). Ergebnis: ein neuer Kanal pro Clustering/Gate und — wenn gewünscht — ein Gate-Set pro "
            "Cluster/Gate, nutzbar als Population in allen Tabs (Statistik, Kinetik, Overlay, Panel-Export).")
        ).pack(padx=8, pady=(8, 4), anchor="w")

        items = self._dr_transfer_items(res)
        lf = ttk.LabelFrame(top, text="Übertragen (Strg/Shift für mehrere)")
        lf.pack(fill="both", expand=True, padx=8, pady=4)
        lb = tk.Listbox(lf, selectmode="extended", exportselection=False, height=min(10, max(3, len(items))))
        lb.pack(fill="both", expand=True, padx=4, pady=4)
        current = self.dr_popsrc_var.get()
        for i, it in enumerate(items):
            lb.insert("end", it["label"])
            if (it["kind"] == "cluster" and it["source"] == current) or (it["kind"] == "gate" and current == "Gates (manuell)"):
                lb.selection_set(i)
        if not items:
            lb.insert("end", "(noch keine Clusterings oder Gates in diesem Ergebnis)")

        opts = ttk.Frame(top)
        opts.pack(fill="x", padx=8, pady=2)
        ttk.Label(opts, text="Nachbarn k:").pack(side="left")
        k_var = tk.StringVar(value=str(DEFAULT_K))
        ttk.Entry(opts, textvariable=k_var, width=5).pack(side="left", padx=4)
        gs_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, text="Gate-Sets anlegen (eins pro Cluster/Gate)", variable=gs_var).pack(side="left", padx=8)
        other_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="auch auf Dateien anwenden, die nicht in der Einbettung waren (gleiche Kanäle nötig)",
                        variable=other_var).pack(anchor="w", padx=8)
        ttk.Label(top, foreground="#777", wraplength=520, justify="left", text=(
            "Hinweis: Nach dem Umbenennen von Clustern erneut übertragen, damit die Gate-Set-Namen stimmen. "
            "Gates/Cluster der 2D-Einbettung werden ebenfalls über die Marker übertragen.")).pack(anchor="w", padx=8)

        status = tk.StringVar(value="")
        ttk.Label(top, textvariable=status, foreground="#555", wraplength=520, justify="left").pack(
            anchor="w", padx=8, pady=4)

        ex = ttk.LabelFrame(top, text="Bereits übertragen (Kanäle in allen Dateien)")
        ex.pack(fill="x", padx=8, pady=4)
        ex_lb = tk.Listbox(ex, height=4, exportselection=False)
        ex_lb.pack(fill="x", padx=4, pady=(4, 2))

        def refresh_existing():
            ex_lb.delete(0, "end")
            for t in self._dr_transfers():
                ex_lb.insert("end", f"{t['channel']}  — {t.get('files', '?')} Datei(en), {len(t.get('gate_sets', []))} "
                                    f"Gate-Set(s), {t.get('created', '')}")

        def remove_selected():
            sel = ex_lb.curselection()
            if not sel:
                return
            t = self._dr_transfers()[sel[0]]
            if not messagebox.askyesno("Übertragung entfernen",
                                       f"Kanal '{t['channel']}' aus allen Dateien entfernen und seine "
                                       f"{len(t.get('gate_sets', []))} Gate-Set(s) löschen?", parent=top):
                return
            self._dr_remove_transfer(t["channel"])
            refresh_existing()
            status.set(f"Entfernt: {t['channel']}")

        ttk.Button(ex, text="Entfernen", command=remove_selected).pack(anchor="e", padx=4, pady=(0, 4))
        refresh_existing()

        def run():
            sel = [items[i] for i in lb.curselection()] if items else []
            if not sel:
                messagebox.showinfo("Nichts gewählt", "Bitte mindestens ein Clustering oder Gate wählen.", parent=top)
                return
            try:
                k = int(k_var.get())
                if k < 1:
                    raise ValueError
            except ValueError:
                messagebox.showwarning("Ungültige Eingabe", "k muss eine ganze Zahl ≥ 1 sein.", parent=top)
                return
            comp = res.params.get("compensation")
            if comp and comp != self.comp_mode and not messagebox.askyesno(
                    "Andere Kompensation",
                    f"Die Einbettung wurde mit Kompensation '{comp}' berechnet, aktiv ist '{self.comp_mode}'. "
                    "Die Marker-Werte passen dann nicht zusammen und die Zuordnung wird ungenau. Trotzdem übertragen?",
                    parent=top):
                return

            def report(text):
                status.set(text)
                self.dr_status_var.set(text)
                top.update_idletasks()

            top.config(cursor="watch")
            self.config(cursor="watch")
            try:
                summary = self._dr_run_transfer(sel, k, gs_var.get(), other_var.get(), report)
            except Exception as exc:
                import traceback

                status.set("Fehlgeschlagen.")
                messagebox.showerror("Übertragung fehlgeschlagen",
                                     f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc(limit=4)}", parent=top)
                return
            finally:
                top.config(cursor="")
                self.config(cursor="")
            status.set(summary)
            self.dr_status_var.set(summary.splitlines()[0])
            refresh_existing()

        bb = ttk.Frame(top)
        bb.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Button(bb, text="Übertragen", command=run).pack(side="left")
        ttk.Button(bb, text="Schließen", command=top.destroy).pack(side="right")
