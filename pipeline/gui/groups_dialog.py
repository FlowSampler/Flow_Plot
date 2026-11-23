"""Sample groups: assigning files to experimental groups (dialog + lookups)."""
from __future__ import annotations

import os
import tkinter as tk
from tkinter import messagebox, ttk

from groups import (
    AUTO_KEYWORD,
    AUTO_MODES,
    AUTO_PATTERNS,
    UNGROUPED,
    auto_groups,
    common_keywords,
    load_groups,
    normalize_order,
    rel_key,
    save_groups,
)


class GroupsMixin:
    """Holds the file -> group assignment of the experiment and the dialog to edit it."""

    def _load_groups_state(self):
        self.group_files, self.group_order = load_groups(self.input_dir) if self.input_dir else ({}, [])

    def _group_of(self, path: str) -> str:
        return self.group_files.get(rel_key(path, self.input_dir), UNGROUPED)

    def _groups_in_order(self, paths: list[str]) -> list[str]:
        """Groups of the given files: in the saved order, 'ohne Gruppe' last."""
        used = {self._group_of(p) for p in paths}
        out = [g for g in self.group_order if g in used]
        out += sorted(used - set(out) - {UNGROUPED})
        if UNGROUPED in used:
            out.append(UNGROUPED)
        return out

    def _open_groups_dialog(self):
        if not self.fcs_paths:
            messagebox.showinfo("Keine Dateien", "Bitte zuerst einen Experiment-Ordner laden.")
            return
        GroupsDialog(self)


class GroupsDialog(tk.Toplevel):
    """Table of all files with their group. Groups can be proposed
    automatically and assigned by hand to the marked files."""

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title("Gruppen zuordnen")
        self.transient(app.winfo_toplevel())
        self.geometry("980x640")
        self.assign: dict[str, str] = dict(app.group_files)
        self.order: list[str] = list(app.group_order)
        self.paths = list(app.fcs_paths)
        self.keys = [rel_key(p, app.input_dir) for p in self.paths]

        ttk.Label(
            self, foreground="#555", wraplength=940, justify="left",
            text="Jede Datei kann genau einer Gruppe angehören (z.B. Bedingung, Spender, Zeitpunkt). Die Gruppen "
                 "werden in 'groups.json' im Experiment-Ordner gespeichert und z.B. im Tab 'Dimensionsreduktion' für "
                 "gleich große Stichproben pro Gruppe und zum Einfärben verwendet. Erst automatisch vorschlagen, dann "
                 "von Hand korrigieren: Dateien markieren (Strg/Shift) → Gruppe eintippen oder wählen → 'Zuweisen'.",
        ).pack(anchor="w", padx=8, pady=(8, 4))

        # ---- automatic proposal ----
        auto = ttk.LabelFrame(self, text="Automatisch vorschlagen")
        auto.pack(fill="x", padx=8, pady=4)
        ttk.Label(auto, text="Nach:").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        self.mode_var = tk.StringVar(value=AUTO_MODES[0])
        mode_combo = ttk.Combobox(auto, textvariable=self.mode_var, values=AUTO_MODES, state="readonly", width=34)
        mode_combo.grid(row=0, column=1, sticky="w", padx=4)
        mode_combo.bind("<<ComboboxSelected>>", lambda e: self._update_mode())
        self.arg_label = ttk.Label(auto, text="")
        self.arg_label.grid(row=0, column=2, sticky="w", padx=(12, 4))
        self.arg_var = tk.StringVar()
        self.arg_entry = ttk.Combobox(auto, textvariable=self.arg_var, width=40)
        self.arg_entry.grid(row=0, column=3, sticky="w", padx=4)
        ttk.Button(auto, text="Vorschlag anwenden (markierte bzw. alle)", command=self._apply_auto).grid(
            row=0, column=4, padx=8)
        self.hint_var = tk.StringVar()
        ttk.Label(auto, textvariable=self.hint_var, foreground="#555").grid(
            row=1, column=0, columnspan=5, sticky="w", padx=4, pady=(0, 4))

        # ---- table + side controls ----
        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=8, pady=4)
        self.tree = ttk.Treeview(body, columns=("file", "group"), show="headings", selectmode="extended")
        self.tree.heading("file", text="Datei", command=lambda: self._sort("file"))
        self.tree.heading("group", text="Gruppe", command=lambda: self._sort("group"))
        self.tree.column("file", width=480)
        self.tree.column("group", width=200)
        vsb = ttk.Scrollbar(body, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="left", fill="y")
        self.tree.bind("<<TreeviewSelect>>", lambda e: self._on_select())

        side = ttk.Frame(body)
        side.pack(side="left", fill="y", padx=(10, 0))
        ttk.Label(side, text="Gruppe für markierte Dateien:").pack(anchor="w")
        self.group_var = tk.StringVar()
        self.group_combo = ttk.Combobox(side, textvariable=self.group_var, width=26)
        self.group_combo.pack(anchor="w", pady=2)
        self.group_combo.bind("<Return>", lambda e: self._assign())
        ttk.Button(side, text="Zuweisen", command=self._assign).pack(fill="x", pady=2)
        ttk.Button(side, text="Gruppe entfernen (ohne Gruppe)", command=self._unassign).pack(fill="x", pady=2)
        ttk.Button(side, text="Alle markieren", command=lambda: self.tree.selection_set(self.tree.get_children())).pack(
            fill="x", pady=(10, 2))

        ttk.Separator(side, orient="horizontal").pack(fill="x", pady=8)
        ttk.Label(side, text="Reihenfolge der Gruppen\n(Legende, Panels):").pack(anchor="w")
        self.order_lb = tk.Listbox(side, height=10, exportselection=False, width=28)
        self.order_lb.pack(fill="x", pady=2)
        row = ttk.Frame(side)
        row.pack(fill="x")
        ttk.Button(row, text="▲", width=4, command=lambda: self._move(-1)).pack(side="left")
        ttk.Button(row, text="▼", width=4, command=lambda: self._move(1)).pack(side="left", padx=4)
        ttk.Button(row, text="Umbenennen...", command=self._rename).pack(side="left")
        self.count_var = tk.StringVar()
        ttk.Label(side, textvariable=self.count_var, foreground="#555", wraplength=200, justify="left").pack(
            anchor="w", pady=(8, 0))

        btns = ttk.Frame(self)
        btns.pack(fill="x", padx=8, pady=8)
        ttk.Button(btns, text="Abbrechen", command=self.destroy).pack(side="right")
        ttk.Button(btns, text="Speichern", command=self._save).pack(side="right", padx=6)

        self._sort_key = None
        self._update_mode()
        self._refresh()
        self.bind("<Escape>", lambda e: self.destroy())
        self.grab_set()

    # ---- helpers ----
    def _update_mode(self):
        mode = self.mode_var.get()
        if mode == AUTO_PATTERNS:
            self.arg_label.configure(text="Muster (durch Komma getrennt):")
            self.arg_entry.configure(values=[], state="normal")
            self.hint_var.set("Beispiel: 'vehicle, Wort, control' — Dateien, deren Name das Muster enthält "
                              "(Groß/klein egal; das längste passende Muster gewinnt).")
        elif mode == AUTO_KEYWORD:
            self.arg_label.configure(text="Keyword:")
            try:
                values = common_keywords(self.paths)
            except Exception:
                values = []
            self.arg_entry.configure(values=values, state="normal")
            if not self.arg_var.get() and values:
                self.arg_var.set(values[0])
            self.hint_var.set("Wert eines FCS-Keywords als Gruppe, z.B. 'TUBE NAME' oder '$SRC' "
                              "(vorgeschlagen werden Keywords, die sich zwischen den Dateien unterscheiden).")
        else:
            self.arg_label.configure(text="")
            self.arg_entry.configure(values=[], state="disabled")
            self.hint_var.set(
                "Dateiname ohne Experiment-Präfix und laufende Nummer: 'I83-E95_04 vehicle lysate' → 'vehicle lysate'."
                if mode == AUTO_MODES[0] else "Name des Unterordners, in dem die Datei liegt.")

    def _selected_keys(self) -> list[str]:
        return [self.keys[int(i)] for i in self.tree.selection()]

    def _refresh(self, keep_selection: bool = True):
        sel = set(self.tree.selection()) if keep_selection else set()
        self.tree.delete(*self.tree.get_children())
        idx = list(range(len(self.keys)))
        if self._sort_key == "group":
            order = {g: i for i, g in enumerate(self.order)}
            idx.sort(key=lambda i: (order.get(self.assign.get(self.keys[i]), 10**6), i))
        for i in idx:
            self.tree.insert("", "end", iid=str(i), values=(self.keys[i], self.assign.get(self.keys[i], UNGROUPED)))
        self.tree.selection_set([s for s in sel if self.tree.exists(s)])
        self.order = normalize_order(self.order, [g for k, g in self.assign.items() if k in set(self.keys)])
        self.order_lb.delete(0, "end")
        counts = {}
        for k in self.keys:
            g = self.assign.get(k, UNGROUPED)
            counts[g] = counts.get(g, 0) + 1
        for g in self.order:
            self.order_lb.insert("end", f"{g}  ({counts.get(g, 0)})")
        self.group_combo.configure(values=self.order)
        n_un = counts.get(UNGROUPED, 0)
        self.count_var.set(f"{len(self.order)} Gruppe(n); {n_un} Datei(en) ohne Gruppe." if n_un
                           else f"{len(self.order)} Gruppe(n); alle Dateien zugeordnet.")

    def _sort(self, key):
        self._sort_key = key if key == "group" else None
        self._refresh()

    def _on_select(self):
        keys = self._selected_keys()
        groups = {self.assign.get(k) for k in keys}
        if len(groups) == 1 and None not in groups:
            self.group_var.set(next(iter(groups)))

    def _apply_auto(self):
        keys = self._selected_keys()
        paths = [p for p, k in zip(self.paths, self.keys) if not keys or k in keys]
        mode = self.mode_var.get()
        try:
            proposal = auto_groups(paths, self.app.input_dir, mode,
                                   patterns=self.arg_var.get().split(","), keyword=self.arg_var.get())
        except Exception as exc:
            messagebox.showerror("Vorschlag fehlgeschlagen", str(exc), parent=self)
            return
        if not proposal:
            messagebox.showinfo("Kein Treffer", "Für keine Datei wurde eine Gruppe gefunden.", parent=self)
            return
        self.assign.update(proposal)
        self._refresh()
        self.hint_var.set(f"{len(proposal)} von {len(paths)} Datei(en) zugeordnet — bitte prüfen und ggf. korrigieren.")

    def _assign(self):
        keys = self._selected_keys()
        group = self.group_var.get().strip()
        if not keys:
            messagebox.showinfo("Nichts markiert", "Bitte zuerst Dateien in der Tabelle markieren.", parent=self)
            return
        if not group or group == UNGROUPED:
            self._unassign()
            return
        for k in keys:
            self.assign[k] = group
        self._refresh()

    def _unassign(self):
        for k in self._selected_keys():
            self.assign.pop(k, None)
        self._refresh()

    def _move(self, d):
        sel = self.order_lb.curselection()
        if not sel:
            return
        i = sel[0]
        j = i + d
        if not 0 <= j < len(self.order):
            return
        self.order[i], self.order[j] = self.order[j], self.order[i]
        self._refresh()
        self.order_lb.selection_set(j)

    def _rename(self):
        sel = self.order_lb.curselection()
        if not sel:
            return
        old = self.order[sel[0]]
        from tkinter import simpledialog

        new = simpledialog.askstring("Gruppe umbenennen", f"Neuer Name für '{old}':", initialvalue=old, parent=self)
        if not new or not new.strip() or new.strip() == old:
            return
        new = new.strip()
        for k, g in list(self.assign.items()):
            if g == old:
                self.assign[k] = new
        self.order[sel[0]] = new
        self.order = list(dict.fromkeys(self.order))
        self._refresh()

    def _save(self):
        # keep assignments of files currently hidden from the list
        try:
            save_groups(self.app.input_dir, self.assign, self.order)
        except OSError as exc:
            messagebox.showerror("Speichern fehlgeschlagen", str(exc), parent=self)
            return
        self.app._load_groups_state()
        if hasattr(self.app, "_refresh_dimred_files"):
            self.app._refresh_dimred_files()
        self.app.status_var.set(
            f"Gruppen gespeichert ({len(self.app.group_order)} Gruppe(n)) in "
            f"{os.path.join(self.app.input_dir, 'groups.json')}.")
        self.destroy()
