"""Feedback / Fehler melden.

Ein Dialog, in dem Nutzer Rückmeldung geben können. Gesendet wird ohne
Zugangsdaten im Programm:

- "Als GitHub-Issue öffnen": öffnet die Seite "Neues Issue" des Repos im
  Browser, Titel und Text sind schon ausgefüllt; der Nutzer prüft und klickt
  dort auf "Submit" (braucht ein kostenloses GitHub-Konto).
- "Per E-Mail": öffnet das Standard-Mailprogramm mit fertiger Nachricht
  (nur sichtbar, wenn FEEDBACK_EMAIL bzw. FLOWPLOT_FEEDBACK_EMAIL gesetzt ist).
- "Text kopieren": für Teams, Chat o.ä.

Ein GitHub-Token im Programm wäre bei einem öffentlichen Repo für jeden
auslesbar — deshalb läuft das Absenden bewusst über den Browser.

Außerdem werden unbehandelte Fehler in Tk-Callbacks mitgeschnitten, damit der
letzte Traceback auf Wunsch angehängt werden kann (Benutzerordner anonymisiert).
"""
from __future__ import annotations

import os
import platform
import sys
import traceback
import tkinter as tk
import urllib.parse
import webbrowser
from tkinter import messagebox, ttk

from version import __version__

REPO_URL = "https://github.com/FlowSampler/Flow_Plot"
# Ziel-Adresse für "Per E-Mail". Leer = Knopf ausgeblendet. Achtung: steht im
# öffentlichen Repo; alternativ nur lokal per Umgebungsvariable setzen.
FEEDBACK_EMAIL = ""

# Browser/Mailprogramme schneiden zu lange URLs ab -> dann Text über die Zwischenablage
_MAX_ISSUE_URL = 7000
_MAX_MAILTO = 1800

# Anzeige -> (Präfix im Titel, GitHub-Label)
CATEGORIES = {
    "Fehler / Absturz": ("Fehler", "bug"),
    "Verbesserungsvorschlag": ("Verbesserung", "enhancement"),
    "Neue Funktion gewünscht": ("Neue Funktion", "enhancement"),
    "Frage / Unklarheit": ("Frage", "question"),
    "Sonstiges": ("Feedback", "feedback"),
}
GENERAL_AREA = "Allgemein / mehrere Bereiche"


def _feedback_email() -> str:
    return os.environ.get("FLOWPLOT_FEEDBACK_EMAIL", "").strip() or FEEDBACK_EMAIL


def _anonymize(text: str) -> str:
    """Benutzerordner (enthält meist den Namen) aus Pfaden entfernen."""
    home = os.path.expanduser("~")
    if home and home != "~":
        for variant in {home, home.replace("\\", "/"), home.replace("/", "\\")}:
            text = text.replace(variant, "~")
    return text


def _system_info() -> str:
    lines = [
        f"- Flow_Plot: {__version__}",
        f"- Python: {platform.python_version()}",
        f"- System: {platform.system()} {platform.release()} ({platform.machine()})",
    ]
    for mod in ("numpy", "matplotlib", "flowkit"):
        m = sys.modules.get(mod)
        if m is not None and getattr(m, "__version__", None):
            lines.append(f"- {mod}: {m.__version__}")
    return "\n".join(lines)


class FeedbackMixin:
    """Menü "Hilfe" + Feedback-Dialog + Mitschnitt des letzten Fehlers."""

    # ------------------------------------------------------------------ Fehler-Mitschnitt

    def _install_error_capture(self):
        """Tk meldet Fehler in Callbacks nur auf der Konsole; hier zusätzlich
        den letzten Traceback merken (für "Fehlermeldung anhängen")."""
        self._last_error_text: str | None = None
        root = self.master
        previous = root.report_callback_exception

        def report(exc, val, tb):
            self._last_error_text = _anonymize("".join(traceback.format_exception(exc, val, tb)))
            previous(exc, val, tb)

        root.report_callback_exception = report

    # ------------------------------------------------------------------ Menü

    def _build_help_menu(self):
        root = self.master
        menubar = tk.Menu(root)
        help_menu = tk.Menu(menubar, tearoff=False)
        help_menu.add_command(label="Feedback geben / Fehler melden...", accelerator="F1",
                              command=self._open_feedback_dialog)
        help_menu.add_separator()
        help_menu.add_command(label="Gemeldete Themen auf GitHub ansehen",
                              command=lambda: webbrowser.open(f"{REPO_URL}/issues"))
        help_menu.add_command(label="Projektseite (Anleitung) öffnen", command=lambda: webbrowser.open(REPO_URL))
        help_menu.add_separator()
        help_menu.add_command(label=f"Version {__version__}", state="disabled")
        menubar.add_cascade(label="Hilfe / Feedback", menu=help_menu)
        root.configure(menu=menubar)
        root.bind_all("<F1>", lambda _e: self._open_feedback_dialog())

    # ------------------------------------------------------------------ Dialog

    def _current_tab_name(self) -> str:
        try:
            return self.notebook.tab(self.notebook.select(), "text")
        except (tk.TclError, AttributeError):
            return GENERAL_AREA

    def _open_feedback_dialog(self):
        existing = getattr(self, "_feedback_win", None)
        if existing is not None and existing.winfo_exists():
            existing.lift()
            existing.focus_force()
            return

        win = self._feedback_win = tk.Toplevel(self)
        win.title("Feedback geben / Fehler melden")
        win.transient(self.master)
        win.minsize(560, 480)
        frm = ttk.Frame(win, padding=12)
        frm.pack(fill="both", expand=True)
        frm.columnconfigure(1, weight=1)

        ttk.Label(
            frm,
            text="Was funktioniert nicht, was fehlt, was ist umständlich? Jede Rückmeldung hilft, "
                 "Flow_Plot schneller zu verbessern.",
            wraplength=520, justify="left",
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))

        ttk.Label(frm, text="Art:").grid(row=1, column=0, sticky="w")
        cat_var = tk.StringVar(value=next(iter(CATEGORIES)))
        ttk.Combobox(frm, textvariable=cat_var, values=list(CATEGORIES), state="readonly").grid(
            row=1, column=1, sticky="ew", pady=2)

        ttk.Label(frm, text="Bereich:").grid(row=2, column=0, sticky="w")
        tabs = []
        try:
            tabs = [self.notebook.tab(t, "text") for t in self.notebook.tabs()]
        except (tk.TclError, AttributeError):
            pass
        area_var = tk.StringVar(value=self._current_tab_name())
        ttk.Combobox(frm, textvariable=area_var, values=tabs + [GENERAL_AREA], state="readonly").grid(
            row=2, column=1, sticky="ew", pady=2)

        ttk.Label(frm, text="Kurzer Titel:").grid(row=3, column=0, sticky="w")
        title_var = tk.StringVar()
        title_entry = ttk.Entry(frm, textvariable=title_var)
        title_entry.grid(row=3, column=1, sticky="ew", pady=2)

        ttk.Label(frm, text="Beschreibung:").grid(row=4, column=0, sticky="nw", pady=(6, 0))
        txt_frame = ttk.Frame(frm)
        txt_frame.grid(row=4, column=1, sticky="nsew", pady=(6, 2))
        frm.rowconfigure(4, weight=1)
        text = tk.Text(txt_frame, height=12, wrap="word", relief="solid", borderwidth=1, undo=True)
        sb = ttk.Scrollbar(txt_frame, command=text.yview)
        text.configure(yscrollcommand=sb.set)
        text.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        ttk.Label(
            frm, text="Bei Fehlern hilfreich: Was haben Sie gemacht? Was ist passiert? Was hätten Sie erwartet?",
            foreground="#555", wraplength=460, justify="left",
        ).grid(row=5, column=1, sticky="w")

        ttk.Label(frm, text="Name / Kontakt:").grid(row=6, column=0, sticky="w", pady=(6, 0))
        contact_var = tk.StringVar()
        ttk.Entry(frm, textvariable=contact_var).grid(row=6, column=1, sticky="ew", pady=(6, 2))
        ttk.Label(frm, text="(optional — für Rückfragen; wird mitgesendet und ist auf GitHub öffentlich sichtbar)",
                  foreground="#555").grid(row=7, column=1, sticky="w")

        sysinfo_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(frm, text="Versionsinfos anhängen (Flow_Plot, Python, Betriebssystem)",
                        variable=sysinfo_var).grid(row=8, column=0, columnspan=2, sticky="w", pady=(8, 0))
        last_error = getattr(self, "_last_error_text", None)
        error_var = tk.BooleanVar(value=bool(last_error))
        err_cb = ttk.Checkbutton(
            frm, variable=error_var,
            text="Letzte Fehlermeldung des Programms anhängen" if last_error
            else "Letzte Fehlermeldung anhängen (seit dem Start ist keine aufgetreten)",
        )
        err_cb.grid(row=9, column=0, columnspan=2, sticky="w")
        if not last_error:
            err_cb.state(["disabled"])
        ttk.Label(
            frm, text="Es werden keine Messdaten und keine Dateinamen gesendet. Bitte auch im Text keine "
                      "Patienten- oder Probandendaten nennen.",
            foreground="#a04000", wraplength=520, justify="left",
        ).grid(row=10, column=0, columnspan=2, sticky="w", pady=(6, 8))

        # ---------------------------------------------------------- Inhalt zusammenbauen

        def collect() -> tuple[str, str, str] | None:
            desc = text.get("1.0", "end").strip()
            title = title_var.get().strip()
            if not desc and not title:
                messagebox.showinfo("Feedback", "Bitte zuerst eine kurze Beschreibung eingeben.", parent=win)
                text.focus_set()
                return None
            if not title:
                first = desc.splitlines()[0]
                title = first if len(first) <= 70 else first[:67].rstrip() + "..."
            prefix, label = CATEGORIES.get(cat_var.get(), ("Feedback", "feedback"))
            full_title = f"[{prefix}] {area_var.get()}: {title}"

            parts = [f"**Art:** {cat_var.get()}", f"**Bereich:** {area_var.get()}", "", "### Beschreibung",
                     desc or "(keine)"]
            if contact_var.get().strip():
                parts += ["", f"**Kontakt:** {contact_var.get().strip()}"]
            if sysinfo_var.get():
                parts += ["", "### Version", _system_info()]
            if error_var.get() and last_error:
                parts += ["", "### Letzte Fehlermeldung", "```", last_error.strip(), "```"]
            parts += ["", "_Gesendet über „Feedback geben“ in Flow_Plot._"]
            return full_title, "\n".join(parts), label

        def copy_text(full: str):
            win.clipboard_clear()
            win.clipboard_append(full)
            win.update()  # Inhalt bleibt in der Zwischenablage, auch wenn der Dialog schließt

        def done(msg: str):
            messagebox.showinfo("Feedback", msg, parent=win)
            win.destroy()

        def send_github():
            data = collect()
            if data is None:
                return
            title, body, label = data
            params = {"title": title, "body": body, "labels": label}
            url = f"{REPO_URL}/issues/new?" + urllib.parse.urlencode(params, quote_via=urllib.parse.quote)
            note = ""
            if len(url) > _MAX_ISSUE_URL:
                copy_text(body)
                params["body"] = ("(Der Text war zu lang für den Link und liegt in der Zwischenablage — "
                                  "bitte hier mit Strg+V einfügen.)")
                url = f"{REPO_URL}/issues/new?" + urllib.parse.urlencode(params, quote_via=urllib.parse.quote)
                note = "\n\nDer Text war zu lang für den Link: bitte im Browser ins Textfeld mit Strg+V einfügen."
            if not webbrowser.open(url):
                copy_text(f"{title}\n\n{body}")
                messagebox.showwarning(
                    "Feedback", f"Der Browser ließ sich nicht öffnen. Der Text liegt in der Zwischenablage; "
                                f"bitte auf {REPO_URL}/issues/new einfügen.", parent=win)
                return
            done("Im Browser ist jetzt ein vorausgefülltes GitHub-Issue geöffnet.\n\n"
                 "Bitte dort kurz prüfen und auf „Create“ bzw. „Submit new issue“ klicken "
                 "(dafür ist ein kostenloses GitHub-Konto nötig)." + note)

        def send_mail():
            data = collect()
            if data is None:
                return
            title, body, _label = data
            email = _feedback_email()

            def mailto(b: str) -> str:
                return f"mailto:{email}?" + urllib.parse.urlencode(
                    {"subject": f"Flow_Plot {title}", "body": b}, quote_via=urllib.parse.quote)

            url = mailto(body)
            note = ""
            if len(url) > _MAX_MAILTO:
                copy_text(body)
                url = mailto("(Text bitte hier mit Strg+V einfügen — er liegt in der Zwischenablage.)")
                note = "\n\nDer Text war zu lang: bitte in der E-Mail mit Strg+V einfügen."
            if not webbrowser.open(url):
                copy_text(body)
                messagebox.showwarning(
                    "Feedback", f"Kein Mailprogramm gefunden. Der Text liegt in der Zwischenablage; "
                                f"bitte an {email} senden.", parent=win)
                return
            done("Das Mailprogramm wurde mit der fertigen Nachricht geöffnet — bitte dort absenden." + note)

        def send_clipboard():
            data = collect()
            if data is None:
                return
            title, body, _label = data
            copy_text(f"{title}\n\n{body}")
            done("Der Text liegt in der Zwischenablage und kann z.B. in Teams oder eine E-Mail "
                 "eingefügt werden (Strg+V).")

        btns = ttk.Frame(frm)
        btns.grid(row=11, column=0, columnspan=2, sticky="ew")
        gh_btn = ttk.Button(btns, text="Als GitHub-Issue öffnen", command=send_github)
        gh_btn.pack(side="left")
        if _feedback_email():
            ttk.Button(btns, text="Per E-Mail senden", command=send_mail).pack(side="left", padx=(6, 0))
        ttk.Button(btns, text="Text kopieren", command=send_clipboard).pack(side="left", padx=(6, 0))
        ttk.Button(btns, text="Abbrechen", command=win.destroy).pack(side="right")
        win.bind("<Escape>", lambda _e: win.destroy())

        if last_error:
            cat_var.set("Fehler / Absturz")
        title_entry.focus_set()
