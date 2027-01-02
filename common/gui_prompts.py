"""Shared desktop GUI (Tkinter) form helpers with dropdowns, folder pickers, and links.

Used on Windows/macOS/Linux desktops when a display is available so users can pick
years, months, models, variants, and folders via GUI dropdowns and paste keys/tokens
alongside inline step-by-step instructions. Falls back cleanly to terminal prompts on
headless hosts, Colab VMs, or when `--no-gui` is passed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
from typing import Any, Sequence
import webbrowser

from common.env_checks import is_colab


class GuiUnavailableError(RuntimeError):
    """Raised when Tkinter GUI cannot be initialized in the current environment."""


@dataclass(frozen=True)
class FormField:
    name: str
    label: str
    kind: str  # "combo" | "entry" | "secret" | "bool" | "dir"
    default: str | bool = ""
    options: Sequence[str] = field(default_factory=tuple)
    help_text: str = ""
    readonly_combo: bool = False


@dataclass(frozen=True)
class LinkButton:
    label: str
    url: str


def can_use_gui(force_gui: bool = False, no_gui: bool = False) -> bool:
    """Return True only when desktop Tkinter dialogs should be offered."""
    if no_gui or os.environ.get("AIWP_NO_GUI", "").strip() in ("1", "true", "yes"):
        return False
    if is_colab():
        return False
    if not force_gui and not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    if not sys.platform.startswith("win") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or sys.platform == "darwin"
    ):
        return False
    try:
        import tkinter  # noqa: F401
        return True
    except Exception:
        return False


def prompt_gui_form(
    title: str,
    fields: Sequence[FormField],
    instructions: str = "",
    links: Sequence[LinkButton] | None = None,
    submit_label: str = "Run",
) -> dict[str, Any] | None:
    """Open a modal Tkinter form with dropdowns/checkboxes/secret entries.

    Returns `{field.name: value}` on submit, `None` if user cancelled, or raises
    `GuiUnavailableError` if no display is available.
    """
    try:
        import tkinter as tk
        from tkinter import filedialog, ttk
    except Exception as exc:
        raise GuiUnavailableError(f"Tkinter not available: {exc}") from exc

    try:
        root = tk.Tk()
    except Exception as exc:
        raise GuiUnavailableError(f"Cannot open GUI window: {exc}") from exc

    root.title(title)
    root.resizable(True, False)
    root.minsize(640, 220)

    outer = ttk.Frame(root, padding=14)
    outer.pack(fill="both", expand=True)

    ttk.Label(outer, text=title, font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 6))

    if instructions.strip():
        guide_frame = ttk.LabelFrame(outer, text="Instructions (Read First)", padding=8)
        guide_frame.pack(fill="x", pady=(0, 10))
        ttk.Label(
            guide_frame,
            text=instructions.strip(),
            justify="left",
            wraplength=680,
        ).pack(anchor="w")

    if links:
        link_row = ttk.Frame(outer)
        link_row.pack(fill="x", pady=(0, 10))
        for link in links:
            ttk.Button(
                link_row,
                text=link.label,
                command=lambda u=link.url: webbrowser.open(u),
            ).pack(side="left", padx=(0, 8))

    form = ttk.Frame(outer)
    form.pack(fill="both", expand=True)
    form.columnconfigure(1, weight=1)

    vars_map: dict[str, tk.Variable] = {}
    row_idx = 0

    for fld in fields:
        if fld.kind == "bool":
            var = tk.BooleanVar(value=bool(fld.default))
            chk = ttk.Checkbutton(form, text=fld.label, variable=var)
            chk.grid(row=row_idx, column=0, columnspan=3, sticky="w", pady=(4, 0))
            vars_map[fld.name] = var
            row_idx += 1
        else:
            ttk.Label(form, text=f"{fld.label}:").grid(row=row_idx, column=0, sticky="w", padx=(0, 10), pady=(4, 0))
            var = tk.StringVar(value=str(fld.default))
            vars_map[fld.name] = var

            if fld.kind == "combo":
                state = "readonly" if fld.readonly_combo else "normal"
                widget = ttk.Combobox(form, textvariable=var, values=list(fld.options), state=state, width=48)
                widget.grid(row=row_idx, column=1, columnspan=2, sticky="ew", pady=(4, 0))
            elif fld.kind == "dir":
                entry = ttk.Entry(form, textvariable=var, width=44)
                entry.grid(row=row_idx, column=1, sticky="ew", pady=(4, 0))

                def _browse(target_var: tk.StringVar = var, cur: str = str(fld.default)) -> None:
                    initial = cur if cur and Path(cur).exists() else str(Path.cwd())
                    chosen = filedialog.askdirectory(initialdir=initial, title=f"Select {fld.label}")
                    if chosen:
                        target_var.set(chosen)

                ttk.Button(form, text="Browse...", command=_browse).grid(row=row_idx, column=2, padx=(6, 0), pady=(4, 0))
            elif fld.kind == "secret":
                entry = ttk.Entry(form, textvariable=var, show="*", width=44)
                entry.grid(row=row_idx, column=1, sticky="ew", pady=(4, 0))
                show_var = tk.BooleanVar(value=False)

                def _toggle(e: ttk.Entry = entry, sv: tk.BooleanVar = show_var) -> None:
                    e.configure(show="" if sv.get() else "*")

                ttk.Checkbutton(form, text="Show", variable=show_var, command=_toggle).grid(
                    row=row_idx, column=2, padx=(6, 0), pady=(4, 0), sticky="w"
                )
            else:
                entry = ttk.Entry(form, textvariable=var, width=48)
                entry.grid(row=row_idx, column=1, columnspan=2, sticky="ew", pady=(4, 0))

            row_idx += 1

        if fld.help_text:
            ttk.Label(
                form,
                text=fld.help_text,
                foreground="#555555",
                font=("Segoe UI", 8),
                wraplength=540,
                justify="left",
            ).grid(row=row_idx, column=1, columnspan=2, sticky="w", pady=(1, 4))
            row_idx += 1

    result: dict[str, Any] = {"accepted": False}

    def _on_submit(_event=None) -> None:
        result["accepted"] = True
        root.quit()

    def _on_cancel(_event=None) -> None:
        result["accepted"] = False
        root.quit()

    btn_row = ttk.Frame(outer)
    btn_row.pack(fill="x", pady=(12, 0))
    ttk.Button(btn_row, text=submit_label, command=_on_submit).pack(side="right")
    ttk.Button(btn_row, text="Cancel", command=_on_cancel).pack(side="right", padx=(0, 8))

    root.protocol("WM_DELETE_WINDOW", _on_cancel)
    root.bind("<Escape>", _on_cancel)
    root.mainloop()

    out: dict[str, Any] | None = None
    if result["accepted"]:
        out = {
            fld.name: (bool(vars_map[fld.name].get()) if fld.kind == "bool" else str(vars_map[fld.name].get()).strip())
            for fld in fields
        }
    try:
        root.destroy()
    except Exception:
        pass
    return out
