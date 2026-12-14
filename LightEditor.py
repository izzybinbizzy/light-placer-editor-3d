"""
Light Placer Editor
A GUI tool for editing Light Placer JSON configuration files
"""

import codecs
import copy
import json
import math
import os
import pathlib
import queue
import re
import shutil
import sys
import threading
from datetime import datetime

# The 3D viewer runs as a second copy of this program started with --lightview; it
# never loads Tk, so it is dispatched before the GUI imports below.
if __name__ == "__main__" and "--lightview" in sys.argv:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from lightview.app import main as _lightview_main
    sys.exit(_lightview_main([a for a in sys.argv[1:] if a != "--lightview"]))

import tkinter as tk
from tkinter import colorchooser, filedialog, messagebox, ttk
import customtkinter as ctk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lightview.link import ViewerLink, log_path as viewer_log_path  # noqa: E402

# -- Theme ----------------------------------------------------------------------
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")

BG_DEEP    = "#0f0f14"
BG_MID     = "#1a1a24"
BG_SURFACE = "#22222f"
ACCENT     = "#5db3f0"
ACCENT_DIM = "#3d7aa6"
TEXT_MAIN  = "#e8dfc8"
TEXT_DIM   = "#7a7468"
TEXT_ERR   = "#c84a3a"
TEXT_OK    = "#6aaa64"
TEXT_WARN  = "#d38b3f"
BORDER     = "#2e2e3e"

FONT_TITLE  = ("Calibri", 22, "bold")
FONT_LABEL  = ("Calibri", 14)
FONT_BODY   = ("Myriad Pro", 14)
FONT_SMALL  = ("Myriad Pro", 12)
FONT_BUTTON = ("Calibri", 14, "bold")
FONT_LOG    = ("Myriad Pro", 12)


_CONFIG_PATH = pathlib.Path.home() / ".lighteditor_config.json"


def themed_entry(parent, textvariable, width=None, **overrides) -> ctk.CTkEntry:
    kwargs = dict(textvariable=textvariable, font=FONT_BODY,
                  fg_color=BG_SURFACE, border_color=BORDER,
                  text_color=TEXT_MAIN)
    if width is not None:
        kwargs["width"] = width
    kwargs.update(overrides)
    return ctk.CTkEntry(parent, **kwargs)


def themed_button(parent, text, command, accent=False, width=None, height=None,
                  **overrides) -> ctk.CTkButton:
    if accent:
        kwargs = dict(fg_color=ACCENT, hover_color=ACCENT_DIM,
                      text_color="#0f0f14")
    else:
        kwargs = dict(fg_color=BG_SURFACE, hover_color=ACCENT_DIM,
                      border_color=ACCENT_DIM, border_width=1,
                      text_color=TEXT_MAIN)
    kwargs.update(text=text, command=command, font=FONT_BUTTON, corner_radius=4)
    if width is not None:
        kwargs["width"] = width
    if height is not None:
        kwargs["height"] = height
    kwargs.update(overrides)
    return ctk.CTkButton(parent, **kwargs)


def themed_option_menu(parent, values, variable, command=None, width=110,
                       height=24, **overrides) -> ctk.CTkOptionMenu:
    kwargs = dict(values=values, variable=variable, font=FONT_SMALL,
                  fg_color=BG_SURFACE, button_color=ACCENT_DIM,
                  button_hover_color=ACCENT, dropdown_fg_color=BG_MID,
                  text_color=TEXT_MAIN, width=width, height=height)
    if command is not None:
        kwargs["command"] = command
    kwargs.update(overrides)
    return ctk.CTkOptionMenu(parent, **kwargs)


# -- Data helpers ---------------------------------------------------------------

def parse_finite_float(raw: str) -> float:
    """float() that also rejects nan / inf (which would write invalid JSON)."""
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError("not finite")
    return val


def _clean_number(val, existing=None, digits=None):
    """Tidy a number before it is written to a file.

    - `digits` rounds away float noise from computed values
      (200 * 0.8 -> 160.0 instead of 160.00000000000003). Typed values are
      passed with digits=None so the user's precision is never altered.
    - Whole numbers are written as ints, unless the value being replaced was
      already a float (so 200.0 stays 200.0 instead of flipping to 200).
    """
    if digits is not None:
        val = round(val, digits)
    if abs(val) < 1e15 and float(val).is_integer():
        return float(val) if isinstance(existing, float) else int(val)
    return val


def detect_json_format(text: str) -> dict:
    indent = 4
    # only the first few lines matter; don't split a multi-MB file
    for line in text.split("\n", 50)[:50]:
        m = re.match(r'^(\t+| +)\S', line)
        if m:
            raw = m.group(1)
            indent = '\t' if '\t' in raw else len(raw)
            break
    crlf    = text.count("\r\n")
    lf_only = text.count("\n") - crlf
    return {"indent": indent,
            "trailing_newline": text.endswith('\n'),
            "newline": "\r\n" if crlf > lf_only else "\n"}


def _compact_encode(data, indent, level=0, ensure_ascii=False) -> str:
    unit = '\t' if indent == '\t' else ' ' * indent
    pad  = unit * level
    pad1 = unit * (level + 1)

    if isinstance(data, dict):
        if not data:
            return '{}'
        items = [
            f'{pad1}{json.dumps(k, ensure_ascii=ensure_ascii)}: '
            f'{_compact_encode(v, indent, level + 1, ensure_ascii)}'
            for k, v in data.items()
        ]
        return '{\n' + ',\n'.join(items) + '\n' + pad + '}'

    if isinstance(data, list):
        if not data:
            return '[]'
        # compact if every element is a primitive
        if all(isinstance(el, (str, int, float, bool)) or el is None for el in data):
            return '[ ' + ', '.join(json.dumps(el, ensure_ascii=ensure_ascii)
                                    for el in data) + ' ]'
        items = [f'{pad1}{_compact_encode(el, indent, level + 1, ensure_ascii)}'
                 for el in data]
        return '[\n' + ',\n'.join(items) + '\n' + pad + ']'

    return json.dumps(data, ensure_ascii=ensure_ascii)


def _decode_bytes(raw: bytes) -> tuple[str, str]:
    """Sniff the encoding from the BOM instead of trial-and-error parsing.
    Returns (text, encoding) where `encoding` is what should be used to write
    the file back out (utf-8-sig keeps its BOM)."""
    if raw.startswith(codecs.BOM_UTF8):
        return raw.decode("utf-8-sig"), "utf-8-sig"
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16"), "utf-16"
    # BOM-less UTF-16: JSON starts with ASCII, so one of the first two bytes is NUL
    if len(raw) >= 2 and raw[0] != 0 and raw[1] == 0:
        return raw.decode("utf-16-le"), "utf-16-le"
    if len(raw) >= 2 and raw[0] == 0 and raw[1] != 0:
        return raw.decode("utf-16-be"), "utf-16-be"
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return raw.decode("latin-1"), "latin-1"


def load_json(path: pathlib.Path):
    raw = path.read_bytes()
    if not raw.strip():
        return None, {}, "utf-8"
    text, encoding = _decode_bytes(raw)
    data = json.loads(text)          # a JSONDecodeError here names the real problem
    return data, detect_json_format(text), encoding


def save_json(path: pathlib.Path, data, fmt: dict = None, encoding: str = "utf-8"):
    """Write atomically (temp file + replace) so a crash mid-write can't leave a
    truncated config, preserving indent, newline style, trailing newline and
    encoding (including a UTF-8 BOM) of the original file."""
    fmt = fmt or {"indent": 4, "trailing_newline": True, "newline": "\n"}
    encoding = encoding or "utf-8"
    newline = fmt.get("newline", "\n")

    def render(ensure_ascii: bool) -> bytes:
        text = _compact_encode(data, fmt.get("indent", 4), ensure_ascii=ensure_ascii)
        if fmt.get("trailing_newline", True):
            text += "\n"
        if newline != "\n":
            text = text.replace("\n", newline)
        return text.encode(encoding)

    try:
        payload = render(False)
    except UnicodeEncodeError:
        # e.g. file was latin-1 and the user typed a character it can't hold
        payload = render(True)

    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        try:
            shutil.copymode(path, tmp)
        except OSError:
            pass
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def collect_json_files(target: pathlib.Path) -> list[pathlib.Path]:
    if target.is_file():
        return [target] if target.suffix.lower() == ".json" else []
    return sorted(target.rglob("*.json"))


def resolve_radius_key(data: dict, field_key: str = "cutoff") -> str:
    """cutoff/radius are mutually exclusive per-entry (ISL vs vanilla);
    resolve to whichever one this entry actually uses."""
    if field_key == "cutoff" and "radius" in data and "cutoff" not in data:
        return "radius"
    return field_key


def _as_list(val) -> list:
    return val if isinstance(val, list) else []


def _has_shadow_flag(data: dict) -> bool:
    raw_flags = data.get("flags", "")
    if isinstance(raw_flags, list):
        tokens = [str(f).strip().lower() for f in raw_flags]
    else:
        tokens = [f.strip().lower() for f in str(raw_flags).split("|") if f.strip()]
    return "shadow" in tokens


def build_search_index(data) -> list:
    """Pre-compute everything search needs (lower-cased ids, light types,
    white/black lists, shadow flag) once per file so repeated searches are
    plain string lookups. Tolerates malformed entries by skipping them.

    Returns a list of (entry_index, entry, ids, lights) where
      ids    = [(key, original, lowered), ...]  formIDs first, then models
      lights = [(lights_index, lights_dict, light_type, light_type_lower,
                 whitelist_lower, blacklist_lower, has_shadow), ...]
    The index goes stale if light data is edited; callers must drop it then.
    """
    index = []
    if not isinstance(data, list):
        return index
    for ei, entry in enumerate(data):
        if not isinstance(entry, dict):
            continue
        ids = []
        for key in ("formIDs", "models"):
            for val in _as_list(entry.get(key)):
                if isinstance(val, str):
                    ids.append((key, val, val.lower()))
        lights = []
        for li, lights_entry in enumerate(_as_list(entry.get("lights"))):
            if not isinstance(lights_entry, dict):
                continue
            d = lights_entry.get("data")
            if not isinstance(d, dict):
                d = {}
            light_type = d.get("light", "")
            if not isinstance(light_type, str):
                light_type = str(light_type)
            lights.append((
                li, lights_entry, light_type, light_type.lower(),
                tuple(str(v).lower() for v in _as_list(lights_entry.get("whiteList"))),
                tuple(str(v).lower() for v in _as_list(lights_entry.get("blackList"))),
                _has_shadow_flag(d),
            ))
        index.append((ei, entry, ids, lights))
    return index


def search_entries(data: list, query: str,
                   filter_whitelist: str = "",
                   filter_blacklist: str = "",
                   filter_light: str = "",
                   filter_shadow_only: bool = False,
                   search_by: str = "id",
                   index: list | None = None) -> list[dict]:
    """
    search_by controls what `query` is matched against:
      "id"    -> formIDs / models (default, original behaviour)
      "light" -> the light's data.light type string, e.g. "DefaultTorch01_Fast"
    filter_whitelist / filter_blacklist / filter_light / filter_shadow_only
    remain available as additional narrowing filters in either mode.

    `index` is the result of build_search_index(data); it is built on the fly
    if omitted.
    """
    q  = query.strip().lower()
    fw = filter_whitelist.strip().lower()
    fb = filter_blacklist.strip().lower()
    fl = filter_light.strip().lower()

    if index is None:
        index = build_search_index(data)
    by_light = search_by == "light"

    results = []
    for ei, entry, ids, lights in index:
        matched_key = matched_val = None
        if by_light:
            matched_key = "light"
        else:
            for key, val, low in ids:
                if q in low:
                    matched_key, matched_val = key, val
                    break
            if matched_key is None:
                continue

        for li, lights_entry, light_type, light_low, wl, bl, shadow in lights:
            if by_light:
                if q not in light_low:
                    continue
                shown = light_type
            else:
                shown = matched_val

            if fw and not any(fw in v for v in wl):
                continue
            if fb and not any(fb in v for v in bl):
                continue
            if fl and fl not in light_low:
                continue
            if filter_shadow_only and not shadow:
                continue
            results.append({
                "entry_index":   ei,
                "lights_index":  li,
                "key_type":      matched_key,
                "matched_value": shown,
                "entry":         entry,
                "lights_entry":  lights_entry,
            })
    return results


def browse_entries(index: list) -> list[dict]:
    """Every light of a file, nothing typed: each row is named by its entry's first formID or
    model (an entry with neither still shows, named "(none)")."""
    out = []
    for ei, entry, ids, lights in index:
        key, val = (ids[0][0], ids[0][1]) if ids else ("", None)
        for li, lights_entry, *_rest in lights:
            out.append({
                "entry_index":   ei,
                "lights_index":  li,
                "key_type":      key,
                "matched_value": val,
                "entry":         entry,
                "lights_entry":  lights_entry,
            })
    return out


def _norm_id(val: str, key: str) -> str:
    """Normalise a formID / model path / node name for comparison
    (case-insensitive; model paths also treat / and \\ as the same separator)."""
    s = str(val).strip().lower()
    if key == "models":
        s = s.replace("/", "\\")
    return s


def _edit_array(container: dict, key: str, tn: str, nn: str,
                new_clean: str, action: str) -> dict | None:
    """Apply add/edit/delete to container[key] if it holds `tn`.
    Returns None if there is no match, else {"changed", "skipped", "emptied"}."""
    vals = container.get(key)
    if not isinstance(vals, list):
        return None
    hits = [i for i, v in enumerate(vals)
            if isinstance(v, str) and _norm_id(v, key) == tn]
    if not hits:
        return None

    out = {"changed": 0, "skipped": 0, "emptied": False}
    if action == "add":
        if any(isinstance(v, str) and _norm_id(v, key) == nn for v in vals):
            out["skipped"] = 1
        else:
            vals.append(new_clean)
            out["changed"] = 1

    elif action == "edit":
        already = any(isinstance(v, str) and _norm_id(v, key) == nn
                      for i, v in enumerate(vals) if i not in hits)
        if already:
            for i in reversed(hits):
                del vals[i]
        else:
            vals[hits[0]] = new_clean
            for i in reversed(hits[1:]):
                del vals[i]
        out["changed"] = 1

    elif action == "delete":
        for i in reversed(hits):
            del vals[i]
        out["changed"] = 1
        if not vals:
            del container[key]
            out["emptied"] = True
    return out


def modify_id_entries(data: list, key: str, target: str, action: str,
                      new_value: str = "") -> dict:
    """
    Add / edit / delete a value in the `formIDs`, `models` or `nodes` array
    wherever it contains `target` (case-insensitive exact match).
    Mutates `data` in place.

      formIDs / models live on the block itself; nodes live on each entry
      inside a block's `lights` list, so for "nodes" every light is checked.

      add    -> append new_value to the same array (skipped if already there)
      edit   -> replace target with new_value (if new_value is already in the
                array, the old value is simply removed to avoid duplicates)
      delete -> remove target; an emptied array is removed. For formIDs/models,
                a block left with neither is removed entirely. For nodes, the
                light itself is kept (and counted as "orphaned" if it also has
                no points).

    Returns counts: matched, changed, skipped, dropped (whole blocks removed),
    orphaned (lights left with neither nodes nor points).
    """
    tn = _norm_id(target, key)
    nn = _norm_id(new_value, key)
    new_clean = new_value.strip()
    result = {"matched": 0, "changed": 0, "skipped": 0,
              "dropped": 0, "orphaned": 0}
    to_drop: dict[int, dict] = {}     # keyed by id() so removal is one pass

    for entry in data:
        if not isinstance(entry, dict):
            continue

        if key == "nodes":
            containers = [l for l in _as_list(entry.get("lights"))
                          if isinstance(l, dict)]
        else:
            containers = [entry]

        for c in containers:
            r = _edit_array(c, key, tn, nn, new_clean, action)
            if r is None:
                continue
            result["matched"] += 1
            result["changed"] += r["changed"]
            result["skipped"] += r["skipped"]
            if r["emptied"]:
                if key == "nodes":
                    if not c.get("points"):
                        result["orphaned"] += 1
                elif not entry.get("formIDs") and not entry.get("models"):
                    to_drop[id(entry)] = entry

    if to_drop:
        data[:] = [e for e in data if id(e) not in to_drop]
        result["dropped"] = len(to_drop)
    return result


_COND_FN = {
    ">": lambda a, b: a > b,
    "≥": lambda a, b: a >= b,
    "<": lambda a, b: a < b,
    "≤": lambda a, b: a <= b,
    "=": lambda a, b: a == b,
    "≠": lambda a, b: a != b,
}


def _apply_action(current: float, op: str, operand: float):
    if op == "Add":
        return current + operand
    if op == "Subtract":
        return current - operand
    if op == "Multiply":
        return current * operand
    if op == "Divide":
        return None if operand == 0 else current / operand
    if op == "Set to":
        return operand
    return None


def apply_rules_to_entry(lights_entry: dict, numeric_rules: dict,
                         string_values: dict) -> dict:
    """Apply set / if-then rules to a single `lights` entry.

    numeric_rules: {field_key: {"mode": "set", "value": x}
                    | {"mode": "conditional", "cond_op", "cond_value",
                       "action_op", "action_value"}}
    string_values: {"light": "...", "externalEmittance": "..."}

    "cutoff" resolves to "radius" for ISL entries; "size" is skipped on radius
    entries; externalEmittance is only touched where it already exists. An
    empty `data` dict is only attached to the entry if something is written.
    Returns {key: new_value} for everything that actually changed.
    """
    data = lights_entry.get("data")
    attached = isinstance(data, dict)
    if not attached:
        data = {}      # scratch; only attached below if something changes
    changed: dict = {}

    for field_key, rule in numeric_rules.items():
        # radius (ISL) entries have no size field
        if field_key == "size" and resolve_radius_key(data) == "radius":
            continue
        target_key = resolve_radius_key(data, field_key)
        existing = data.get(target_key)

        if rule["mode"] == "set":
            new_val = _clean_number(rule["value"], existing)
        else:
            if target_key not in data:
                continue  # can't evaluate the condition; leave untouched
            try:
                current = float(data[target_key])
            except (TypeError, ValueError):
                continue
            if not _COND_FN[rule["cond_op"]](current, rule["cond_value"]):
                continue
            raw = _apply_action(current, rule["action_op"], rule["action_value"])
            if raw is None or not math.isfinite(raw):
                continue
            new_val = _clean_number(raw, existing, digits=6)

        if existing != new_val:
            data[target_key] = new_val
            changed[target_key] = new_val

    for key, val in string_values.items():
        if key == "externalEmittance" and key not in data:
            continue
        if data.get(key) != val:
            data[key] = val
            changed[key] = val

    if changed and not attached:
        lights_entry["data"] = data
    return changed


def _undo_text(data) -> str:
    """A file's loaded data as compact JSON: what an undo step stores and compares."""
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def _unless_typing(event, fn):
    """Ctrl+Z / Ctrl+Y undo the editor's changes, except while typing in a text box."""
    w = event.widget
    if isinstance(w, (tk.Entry, tk.Text)) or w.winfo_class() in ("Entry", "TEntry", "Text"):
        return None
    fn()
    return "break"


def _num_out(x: float):
    """A number as Light Placer files write it: whole numbers as ints, the rest to 4 places."""
    x = round(float(x), 4)
    return int(x) if x == int(x) and abs(x) < 1e15 else x


def _fmt_num(x) -> str:
    try:
        return str(_num_out(x))
    except (TypeError, ValueError):
        return str(x)


def format_vec(v) -> str:
    return ", ".join(_fmt_num(x) for x in v) if isinstance(v, (list, tuple)) else ""


def parse_vec(text: str) -> list:
    """'1, 2, 3' or '1 2 3' -> three finite numbers."""
    parts = [s for s in re.split(r"[,\s]+", text.strip().strip("[]")) if s]
    if len(parts) != 3:
        raise ValueError("needs three numbers: x, y, z")
    return [_num_out(parse_finite_float(s)) for s in parts]


def format_points(pts) -> str:
    if not isinstance(pts, list):
        return ""
    return "; ".join(format_vec(p) for p in pts if isinstance(p, (list, tuple)))


def parse_points(text: str) -> list:
    """'x, y, z; x, y, z' -> a list of points."""
    out = [parse_vec(chunk) for chunk in text.split(";") if chunk.strip()]
    if not out:
        raise ValueError("needs at least one point: x, y, z")
    return out


def parse_name_list(text: str) -> list:
    return [s.strip() for s in text.split(",") if s.strip()]


def format_name_list(v) -> str:
    return ", ".join(str(x) for x in v) if isinstance(v, list) else ""


def format_flags(v) -> str:
    if isinstance(v, list):
        return "|".join(str(x) for x in v)
    return str(v) if v else ""


# the second row of the edit panel: (key, label, where it lives, how it is read, how it is shown)
EXTRA_FIELDS = (
    ("points", "Points  (x, y, z; ...)", "entry", parse_points, format_points),
    ("offset", "Offset  (x, y, z)", "data", parse_vec, format_vec),
    ("rotation", "Rotation  (x, y, z degrees)", "data", parse_vec, format_vec),
    ("color", "Color  (r, g, b)", "data", parse_vec, format_vec),
    ("flags", "Flags  (A|B)", "data", lambda s: s.strip(), format_flags),
    ("whiteList", "whiteList  (a, b)", "entry", parse_name_list, format_name_list),
    ("blackList", "blackList  (a, b)", "entry", parse_name_list, format_name_list),
)


def apply_extras(lights_entry: dict, values: dict) -> dict:
    """Write the edit panel's second-row values into one `lights` entry; returns what changed.
    Points are written only where the entry places by points (an entry placed by nodes keeps its
    nodes); an empty whiteList / blackList removes the key; all-zero offset / rotation is not added
    where the entry had none."""
    changed = {}
    data = lights_entry.get("data")
    if not isinstance(data, dict):
        data = None
    for key, _label, where, _parse, _fmt in EXTRA_FIELDS:
        if key not in values:
            continue
        val = values[key]
        if where == "entry":
            if key == "points" and isinstance(lights_entry.get("nodes"), list) and "points" not in lights_entry:
                continue
            if isinstance(val, list) and not val and key in ("whiteList", "blackList"):
                if key in lights_entry:
                    del lights_entry[key]
                    changed[key] = []
                continue
            if lights_entry.get(key) != val:
                lights_entry[key] = val
                changed[key] = val
        else:
            if data is None:
                data = lights_entry["data"] = {}
            if key in ("offset", "rotation") and key not in data and not any(val):
                continue
            if key == "flags" and isinstance(data.get("flags"), list):
                val = [s.strip() for s in str(val).split("|") if s.strip()]
            if data.get(key) != val:
                data[key] = val
                changed[key] = val
    return changed


# -- Reusable widgets -----------------------------------------------------------

class NumericField(ctk.CTkFrame):
    def __init__(self, parent, label, **kwargs):
        super().__init__(parent, fg_color="transparent", **kwargs)
        self._label = ctk.CTkLabel(self, text=label, font=FONT_LABEL,
                                   text_color=TEXT_DIM, anchor="w")
        self._label.pack(anchor="w")
        self.var = tk.StringVar()
        self.entry = themed_entry(self, self.var, width=120)
        self.entry.pack(fill="x")
        self._err_label = ctk.CTkLabel(self, text="", font=FONT_SMALL,
                                       text_color=TEXT_ERR, height=14)
        # not packed until there's actually an error to show — an always-visible
        # empty line here was the main source of the wide gap between rows

    def _show_error(self, text: str, color: str = TEXT_ERR):
        self._err_label.configure(text=text, text_color=color)
        if not self._err_label.winfo_manager():
            self._err_label.pack(anchor="w", pady=(1, 0))

    def _hide_error(self):
        self._err_label.configure(text="")
        if self._err_label.winfo_manager():
            self._err_label.pack_forget()

    def disable(self, reason: str = "N/A"):
        self.entry.configure(state="disabled",
                             fg_color=BG_DEEP, border_color=BG_DEEP,
                             text_color=TEXT_DIM)
        self._show_error(reason, color=TEXT_DIM)

    def enable(self):
        self.entry.configure(state="normal",
                             fg_color=BG_SURFACE, border_color=BORDER,
                             text_color=TEXT_MAIN)
        self._hide_error()

    @property
    def is_disabled(self) -> bool:
        return self.entry.cget("state") == "disabled"

    def get_float(self):
        raw = self.var.get().strip()
        if raw == "":
            return True, None
        try:
            return True, parse_finite_float(raw)
        except ValueError:
            self._show_error("Must be a number")
            return False, None

    def clear_error(self):
        self._hide_error()

    def set(self, val):
        self.var.set("" if val is None else str(val))

    def set_label(self, text: str):
        self._label.configure(text=text)

    def get(self):
        return self.var.get()


class StringField(ctk.CTkFrame):
    def __init__(self, parent, label, placeholder="", **kwargs):
        super().__init__(parent, fg_color="transparent", **kwargs)
        ctk.CTkLabel(self, text=label, font=FONT_LABEL,
                     text_color=TEXT_DIM, anchor="w").pack(anchor="w")
        self.var = tk.StringVar()
        self.entry = themed_entry(self, self.var, placeholder_text=placeholder)
        self.entry.pack(fill="x")

    def disable(self, reason: str = ""):
        self.entry.configure(state="disabled",
                             fg_color=BG_DEEP, border_color=BG_DEEP,
                             text_color=TEXT_DIM,
                             placeholder_text_color=TEXT_DIM)
        if reason:
            self.entry.configure(placeholder_text=reason)

    def enable(self):
        self.entry.configure(state="normal",
                             fg_color=BG_SURFACE, border_color=BORDER,
                             text_color=TEXT_MAIN)

    @property
    def is_disabled(self) -> bool:
        return self.entry.cget("state") == "disabled"

    def get(self) -> str:
        return self.var.get()

    def set(self, val: str):
        self.var.set(val if val is not None else "")


class FieldRuleRow(ctk.CTkFrame):
    MODES      = ["Off", "Set value", "If / Then"]
    COND_OPS   = [">", "≥", "<", "≤", "=", "≠"]
    ACTION_OPS = ["Add", "Subtract", "Multiply", "Divide", "Set to"]

    def __init__(self, parent, field_key: str, label: str, **kwargs):
        super().__init__(parent, fg_color=BG_DEEP, border_color=BORDER,
                         border_width=1, corner_radius=6, **kwargs)
        self.field_key = field_key

        top = ctk.CTkFrame(self, fg_color="transparent")
        top.pack(fill="x", padx=8, pady=4)

        ctk.CTkLabel(top, text=label, font=FONT_LABEL,
                     text_color=TEXT_MAIN, width=130, anchor="w").pack(side="left")

        self._mode_var = tk.StringVar(value="Off")
        themed_option_menu(top, self.MODES, self._mode_var,
                           command=self._on_mode_change).pack(side="left", padx=(8, 0))

        # set value body packed inline, to the right of the mode dropdown
        self._set_body = ctk.CTkFrame(top, fg_color="transparent")
        self._set_var = tk.StringVar()
        ctk.CTkLabel(self._set_body, text="value:", font=FONT_SMALL,
                     text_color=TEXT_DIM).pack(side="left", padx=(0, 4))
        themed_entry(self._set_body, self._set_var, width=90).pack(side="left")

        # if/then body packed inline, to the right of the mode dropdown
        self._cond_body = ctk.CTkFrame(top, fg_color="transparent")

        ctk.CTkLabel(self._cond_body, text="if value", font=FONT_SMALL,
                     text_color=TEXT_DIM).pack(side="left", padx=(0, 4))
        self._cond_op_var = tk.StringVar(value=self.COND_OPS[0])
        themed_option_menu(self._cond_body, self.COND_OPS, self._cond_op_var,
                           width=50).pack(side="left", padx=(0, 4))
        self._cond_val_var = tk.StringVar()
        themed_entry(self._cond_body, self._cond_val_var,
                    width=70).pack(side="left", padx=(0, 10))

        ctk.CTkLabel(self._cond_body, text="then", font=FONT_SMALL,
                     text_color=TEXT_DIM).pack(side="left", padx=(0, 4))
        self._action_op_var = tk.StringVar(value=self.ACTION_OPS[0])
        themed_option_menu(self._cond_body, self.ACTION_OPS, self._action_op_var,
                           width=90).pack(side="left", padx=(0, 4))
        self._action_val_var = tk.StringVar()
        themed_entry(self._cond_body, self._action_val_var, width=70).pack(side="left")

        # not packed until there is an error to show (saves a blank line per row)
        self._err_label = ctk.CTkLabel(self, text="", font=FONT_SMALL,
                                       text_color=TEXT_ERR, anchor="w")

    def _set_err(self, text: str = ""):
        self._err_label.configure(text=text)
        if text and not self._err_label.winfo_manager():
            self._err_label.pack(fill="x", padx=8, pady=(0, 4))
        elif not text and self._err_label.winfo_manager():
            self._err_label.pack_forget()

    def _on_mode_change(self, value):
        self._set_body.pack_forget()
        self._cond_body.pack_forget()
        self._set_err("")
        if value == "Set value":
            self._set_body.pack(side="left", padx=(12, 0))
        elif value == "If / Then":
            self._cond_body.pack(side="left", padx=(12, 0))

    def get_rule(self):
        """None if the row is Off (or blank), a rule dict if valid, or
        False if invalid — in which case an inline error is already shown."""
        mode = self._mode_var.get()
        self._set_err("")

        if mode == "Off":
            return None

        if mode == "Set value":
            raw = self._set_var.get().strip()
            if raw == "":
                return None
            try:
                return {"mode": "set", "value": parse_finite_float(raw)}
            except ValueError:
                self._set_err("Value must be a number")
                return False

        # If / Then
        cond_raw = self._cond_val_var.get().strip()
        act_raw  = self._action_val_var.get().strip()
        if cond_raw == "" and act_raw == "":
            return None
        if cond_raw == "" or act_raw == "":
            self._set_err("Both the condition and action values are required")
            return False
        try:
            cond_val = parse_finite_float(cond_raw)
        except ValueError:
            self._set_err("Condition value must be a number")
            return False
        try:
            act_val = parse_finite_float(act_raw)
        except ValueError:
            self._set_err("Action value must be a number")
            return False

        action_op = self._action_op_var.get()
        if action_op == "Divide" and act_val == 0:
            self._set_err("Cannot divide by zero")
            return False

        return {
            "mode":         "conditional",
            "cond_op":      self._cond_op_var.get(),
            "cond_value":   cond_val,
            "action_op":    action_op,
            "action_value": act_val,
        }


class AdvancedBulkEditBar(ctk.CTkFrame):
    NUMERIC_FIELDS = [
        ("cutoff",          "Cutoff / Radius"),
        ("size",            "Size"),
        ("fade",            "Fade"),
        ("shadowDepthBias", "Shadow Depth Bias"),
    ]

    def __init__(self, parent, on_apply, **kwargs):
        super().__init__(parent, fg_color="transparent", **kwargs)
        self._on_apply = on_apply
        self._rows: dict[str, FieldRuleRow] = {}

        rows_frame = ctk.CTkFrame(self, fg_color="transparent")
        rows_frame.pack(fill="x")
        for key, label in self.NUMERIC_FIELDS:
            row = FieldRuleRow(rows_frame, key, label)
            row.pack(fill="x", pady=(0, 4))
            self._rows[key] = row

        str_box = ctk.CTkFrame(self, fg_color=BG_DEEP, border_color=BORDER,
                               border_width=1, corner_radius=6)
        str_box.pack(fill="x")

        str_row = ctk.CTkFrame(str_box, fg_color="transparent")
        str_row.pack(fill="x", padx=8, pady=4)
        str_row.columnconfigure(0, weight=1)
        str_row.columnconfigure(1, weight=1)

        self._sf_light = StringField(str_row, "Light (set value)",
                                     placeholder="e.g. DefaultTorch01_Fast")
        self._sf_light.grid(row=0, column=0, padx=(0, 10), sticky="ew")

        self._sf_ee = StringField(str_row, "External Emittance (set value)",
                                  placeholder="leave blank to skip")
        self._sf_ee.grid(row=0, column=1, padx=(0, 10), sticky="ew")

        themed_button(str_row, "Apply to All Matches", self._apply,
                      accent=True, height=28, width=160).grid(row=0, column=2, sticky="s")

    def _apply(self):
        numeric_rules: dict[str, dict] = {}
        for key, row in self._rows.items():
            result = row.get_rule()
            if result is False:
                return  # invalid input; the row already shows its own error
            if result is not None:
                numeric_rules[key] = result

        string_values: dict[str, str] = {}
        light_val = self._sf_light.get().strip()
        if light_val:
            string_values["light"] = light_val
        ee_val = self._sf_ee.get().strip()
        if ee_val:
            string_values["externalEmittance"] = ee_val

        if not numeric_rules and not string_values:
            self._on_apply(None, None)  # let the caller decide how to warn
            return

        self._on_apply(numeric_rules, string_values)


# -- Results window (Treeview) --------------------------------------------------

_KIND_LABELS = {"formIDs": "formID", "models": "model", "light": "light type"}

# (column id, heading, width, anchor, numeric)
_RESULT_COLUMNS = [
    ("file",   "File",           170, "w", False),
    ("match",  "Match",          240, "w", False),
    ("kind",   "Type",            70, "w", False),
    ("idx",    "#",               40, "e", True),
    ("light",  "Light",          190, "w", False),
    ("radius", "Cutoff/Radius",  134, "e", True),
    ("size",   "Size",            56, "e", True),
    ("fade",   "Fade",            56, "e", True),
    ("bias",   "Depth Bias",     102, "e", True),
]
_NUMERIC_COLS = {c[0] for c in _RESULT_COLUMNS if c[4]}


def _fmt_cell(val) -> str:
    return "" if val is None else str(val)


def _row_values(match: dict, filename: str) -> tuple:
    """The Treeview cells for one match, read live from the entry's data."""
    data = match["lights_entry"].get("data")
    if not isinstance(data, dict):
        data = {}
    use_radius = resolve_radius_key(data) == "radius"
    return (
        filename,
        match["matched_value"] or "(none)",
        _KIND_LABELS.get(match["key_type"], match["key_type"]),
        match["lights_index"],
        _fmt_cell(data.get("light")),
        _fmt_cell(data.get("radius" if use_radius else "cutoff")),
        "–" if use_radius else _fmt_cell(data.get("size")),
        _fmt_cell(data.get("fade")),
        _fmt_cell(data.get("shadowDepthBias")),
    )


def _list_preview(label: str, items, show_empty: bool) -> str:
    vals = [str(v) for v in _as_list(items)]
    if not vals:
        return f"{label}: NONE" if show_empty else ""
    more = f"  (+{len(vals) - 2} more)" if len(vals) > 2 else ""
    return f"{label}: {', '.join(vals[:2])}{more}"


def _open_path(path):
    """Open a file or folder with what the system opens it with."""
    try:
        if sys.platform == "win32":
            os.startfile(str(path))
        else:
            import subprocess
            subprocess.Popen(["xdg-open", str(path)])
    except OSError as e:
        messagebox.showerror("Could not open", str(e))


def _show_in_folder(path):
    """The file manager at the file's folder, the file selected where the system can."""
    try:
        if sys.platform == "win32":
            import subprocess
            subprocess.Popen(["explorer", "/select,", str(path)])
        else:
            _open_path(pathlib.Path(path).parent)
    except OSError as e:
        messagebox.showerror("Could not open", str(e))


def _common_folder(paths):
    if not paths:
        return None
    try:
        return pathlib.Path(os.path.commonpath([str(pathlib.Path(q).parent) for q in paths]))
    except ValueError:
        return None


class ResultsWindow(ctk.CTkToplevel):
    """Search results as a sortable table (ttk.Treeview) with one edit panel.

    Rows are inserted in small batches so a large result set never freezes the
    window, and edits refresh the affected rows in place instead of rebuilding
    the whole table. Select one row to edit it, or several (Ctrl/Shift-click,
    Ctrl+A) to write the panel's non-blank fields to all of them.
    """

    CHUNK = 500     # rows inserted per UI tick

    def __init__(self, master, on_mark_unsaved, on_log, get_target_path, on_view_3d=None,
                 get_files=None, browse=None, get_data=None, on_structure=None, rerun_search=None,
                 on_undo=None, on_redo=None):
        super().__init__(master)
        self.title("Lights — Light Placer Editor")
        self.geometry("1180x780")
        self.minsize(860, 520)
        self.configure(fg_color=BG_DEEP)

        self._on_mark_unsaved = on_mark_unsaved
        self._on_log          = on_log
        self._get_target_path = get_target_path
        self._on_view_3d      = on_view_3d
        self._get_files       = get_files     # every loaded file, for the browse list
        self._browse          = browse        # files -> every light in them
        self._get_data        = get_data      # a file -> its loaded entries (the list itself)
        self._on_structure    = on_structure  # lights / entries added or removed in a file
        self._rerun_search    = rerun_search  # the last typed search, run again
        self._on_undo         = on_undo
        self._on_redo         = on_redo
        self._file_paths: dict[str, list] = {}

        self._all_matches: list[tuple[pathlib.Path, dict]] = []
        self._gen:       int = 0          # bumped per repopulate; stale batches bail out
        self._base:      pathlib.Path | None = None   # set in directory mode
        self._edited:    set[str] = set()  # iids edited this session
        self._sort_col:  str | None = None
        self._sort_rev:  bool = False

        self.protocol("WM_DELETE_WINDOW", self.withdraw)
        self.bind("<Escape>", lambda _e: self.withdraw())
        for seq, fn in (("<Control-z>", lambda: self._on_undo and self._on_undo()),
                        ("<Control-y>", lambda: self._on_redo and self._on_redo()),
                        ("<Control-Shift-Z>", lambda: self._on_redo and self._on_redo())):
            self.bind(seq, lambda e, fn=fn: _unless_typing(e, fn))

        self._build_ui()
        self._refresh_panel()

    def destroy(self):
        self._gen += 1                    # cancel any in-flight row batches
        super().destroy()

    # -- UI construction ----------------------------------------------------

    def _build_ui(self):
        hdr = ctk.CTkFrame(self, fg_color=BG_MID, corner_radius=0, height=44)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        self._summary_label = ctk.CTkLabel(
            hdr, text="No search results yet.",
            font=FONT_LABEL, text_color=TEXT_MAIN, anchor="w")
        self._summary_label.pack(side="left", padx=16)
        self._progress_label = ctk.CTkLabel(
            hdr, text="", font=FONT_SMALL, text_color=ACCENT)
        self._progress_label.pack(side="right", padx=16)

        # edit panel is packed first (side=bottom) so it is never squeezed out
        self._build_panel()

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=16, pady=(8, 4))
        # left: every loaded file by folder - a click shows all its lights, nothing to type
        fwrap = ctk.CTkFrame(body, fg_color=BG_MID, corner_radius=6, width=330)
        fwrap.pack(side="left", fill="y", padx=(0, 8))
        fwrap.pack_propagate(False)
        wrap = ctk.CTkFrame(body, fg_color=BG_MID, corner_radius=6)
        wrap.pack(side="left", fill="both", expand=True)
        wrap.grid_rowconfigure(0, weight=1)
        wrap.grid_columnconfigure(0, weight=1)

        style = ttk.Style(self)
        style.theme_use("clam")           # the only theme that honours these colours
        style.configure("Lights.Treeview",
                        background=BG_SURFACE, fieldbackground=BG_SURFACE,
                        foreground=TEXT_MAIN, borderwidth=0, rowheight=24,
                        font=FONT_SMALL)
        style.map("Lights.Treeview",
                  background=[("selected", ACCENT_DIM)],
                  foreground=[("selected", "#ffffff")])
        style.configure("Lights.Treeview.Heading",
                        background=BG_DEEP, foreground=TEXT_MAIN,
                        relief="flat", font=("Myriad Pro", 12, "bold"))
        style.map("Lights.Treeview.Heading",
                  background=[("active", BG_SURFACE)])

        cols = [c[0] for c in _RESULT_COLUMNS]
        self._tree = ttk.Treeview(wrap, style="Lights.Treeview", columns=cols,
                                  show="headings", selectmode="extended")
        for cid, head, width, anchor, _num in _RESULT_COLUMNS:
            self._tree.heading(cid, text=head, anchor=anchor,
                               command=lambda c=cid: self._sort_by(c))
            self._tree.column(cid, width=width, anchor=anchor,
                              stretch=cid in ("file", "match", "light"))
        self._tree.tag_configure("edited", foreground=TEXT_OK)

        vsb = ctk.CTkScrollbar(wrap, command=self._tree.yview,
                               button_color=ACCENT_DIM, button_hover_color=ACCENT)
        hsb = ctk.CTkScrollbar(wrap, orientation="horizontal",
                               command=self._tree.xview,
                               button_color=ACCENT_DIM, button_hover_color=ACCENT)
        self._tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self._tree.grid(row=0, column=0, sticky="nsew", padx=(4, 0), pady=(4, 0))
        vsb.grid(row=0, column=1, sticky="ns", pady=(4, 0))
        hsb.grid(row=1, column=0, sticky="ew", padx=(4, 0))

        self._tree.bind("<<TreeviewSelect>>", lambda _e: self._refresh_panel())
        self._tree.bind("<Control-a>", self._select_all)
        self._tree.bind("<Double-1>", self._on_double_click)
        self._tree.bind("<F3>", lambda _e: self._view_3d())
        self._tree.bind("<Button-3>", self._row_menu)

        ctk.CTkLabel(fwrap, text="Loaded files  -  click one to see its lights",
                     font=FONT_SMALL, text_color=TEXT_DIM, anchor="w").pack(fill="x", padx=8, pady=(6, 2))
        fbox = ctk.CTkFrame(fwrap, fg_color="transparent")
        fbox.pack(fill="both", expand=True, padx=(4, 0), pady=(0, 4))
        self._files = ttk.Treeview(fbox, style="Lights.Treeview", show="tree", selectmode="browse")
        self._files.column("#0", width=300, stretch=True)
        fsb = ctk.CTkScrollbar(fbox, command=self._files.yview,
                               button_color=ACCENT_DIM, button_hover_color=ACCENT)
        self._files.configure(yscrollcommand=fsb.set)
        fsb.pack(side="right", fill="y")
        self._files.pack(side="left", fill="both", expand=True)
        self._files.bind("<<TreeviewSelect>>", self._on_file_select)
        self._files.bind("<Double-1>", self._on_file_double)
        self._files.bind("<Return>", self._on_file_double)
        self._files.bind("<Button-3>", self._file_menu)
        self.refresh_files()

    # -- The browse list -----------------------------------------------------

    def refresh_files(self):
        """Every loaded file, in its folders under the loaded directory, with its light count."""
        t = self._files
        keep = t.selection()
        t.delete(*t.get_children(""))
        self._file_paths = {}
        files = list(self._get_files()) if self._get_files else []
        if not files:
            t.insert("", "end", iid="none", text="Nothing loaded yet")
            return
        target = self._get_target_path()
        base = target if (target is not None and target.is_dir()) else None
        counts = {}
        for f in files:
            rows = self._browse([f]) if self._browse else []
            counts[f] = len(rows) if rows is not None else 0
        total = sum(counts.values())
        t.insert("", "end", iid="all", open=True,
                 text=f"All files  ({len(files)} file{'s' if len(files) != 1 else ''}, {total} lights)")
        self._file_paths["all"] = files
        open_folders = len(files) <= 60
        for f in sorted(files, key=lambda q: str(q).lower()):
            try:
                rel = f.relative_to(base) if base is not None else pathlib.Path(f.name)
            except ValueError:
                rel = pathlib.Path(f.name)
            parent, acc = "all", []
            for part in rel.parts[:-1]:
                acc.append(part.lower())
                key = "d:" + "/".join(acc)
                if key not in self._file_paths:
                    t.insert(parent, "end", iid=key, text=part + "/", open=open_folders)
                    self._file_paths[key] = []
                self._file_paths[key].append(f)
                parent = key
            iid = "f:" + str(f)
            t.insert(parent, "end", iid=iid, text=f"{rel.name}  ({counts[f]})")
            self._file_paths[iid] = [f]
        for key, paths in self._file_paths.items():     # folder totals
            if key.startswith("d:"):
                n = sum(counts[f] for f in paths)
                t.item(key, text=t.item(key, "text") + f"  ({n})")
        keep = [k for k in keep if t.exists(k)]
        if keep:
            t.selection_set(keep)

    def select_file_node(self, iid: str = "all"):
        if self._files.exists(iid):
            self._files.selection_set(iid)
            self._files.focus(iid)
            self._files.see(iid)

    def _on_file_double(self, event=None):
        """A file: its first light opens in the 3D viewer (a folder just opens or closes, as usual)."""
        iid = self._files.focus()
        if event is not None and getattr(event, "y", None) is not None and event.type != tk.EventType.KeyPress:
            iid = self._files.identify_row(event.y) or iid
        if not iid.startswith("f:"):
            return None
        self._view_file(iid)
        return "break"

    def _view_file(self, iid: str):
        if self._files.selection() != (iid,):
            self._files.selection_set(iid)
            self._on_file_select()
        if self._all_matches and self._tree.exists("0"):
            first = self._tree.get_children("")[0]
            self._tree.selection_set(first)
            self._tree.focus(first)
            self._tree.see(first)
            self._view_3d()
        else:
            self._on_log("INFO", "That file has no lights to show in 3D.")

    def _menu(self):
        return tk.Menu(self, tearoff=0, bg=BG_SURFACE, fg=TEXT_MAIN, activebackground=ACCENT_DIM,
                       activeforeground="#ffffff", bd=0, relief="flat", font=FONT_SMALL)

    def _file_menu(self, event):
        iid = self._files.identify_row(event.y)
        if not iid or iid not in self._file_paths:
            return
        self._files.selection_set(iid)
        self._files.focus(iid)
        m = self._menu()
        paths = self._file_paths[iid]
        if iid.startswith("f:"):
            f = paths[0]
            m.add_command(label="View in 3D", command=lambda: self._view_file(iid))
            m.add_command(label="Show its lights", command=self._on_file_select)
            m.add_separator()
            m.add_command(label="Open the file", command=lambda: _open_path(f))
            m.add_command(label="Show in folder", command=lambda: _show_in_folder(f))
            m.add_command(label="Copy path", command=lambda: self._copy(str(f)))
        else:
            folder = _common_folder(paths)
            m.add_command(label="Show all their lights", command=self._on_file_select)
            if folder is not None:
                m.add_command(label="Open the folder", command=lambda: _open_path(folder))
                m.add_command(label="Copy folder path", command=lambda: self._copy(str(folder)))
            m.add_separator()
            m.add_command(label="Expand all", command=lambda: self._open_all(iid, True))
            m.add_command(label="Collapse all", command=lambda: self._open_all(iid, False))
        m.tk_popup(event.x_root, event.y_root)
        m.grab_release()

    def _row_menu(self, event):
        iid = self._tree.identify_row(event.y)
        if not iid:
            return
        if iid not in self._tree.selection():
            self._tree.selection_set(iid)
        self._tree.focus(iid)
        f = self._all_matches[int(iid)][0]
        m = self._menu()
        m.add_command(label="View in 3D   (F3)", command=self._view_3d)
        m.add_command(label="Edit values", command=lambda: self._f_light.entry.focus_set())
        m.add_command(label="Select all   (Ctrl+A)", command=self._select_all)
        m.add_separator()
        m.add_command(label="Duplicate this light", command=lambda: self._structure(iid, "dup_light"))
        m.add_command(label="Delete this light", command=lambda: self._structure(iid, "del_light"))
        m.add_command(label="Duplicate this entry (its models / forms and all its lights)",
                      command=lambda: self._structure(iid, "dup_entry"))
        m.add_command(label="Delete this entry", command=lambda: self._structure(iid, "del_entry"))
        m.add_separator()
        m.add_command(label="Undo   (Ctrl+Z)", command=lambda: self._on_undo and self._on_undo())
        m.add_command(label="Redo   (Ctrl+Y)", command=lambda: self._on_redo and self._on_redo())
        m.add_separator()
        m.add_command(label="Open the file", command=lambda: _open_path(f))
        m.add_command(label="Show in folder", command=lambda: _show_in_folder(f))
        m.add_command(label="Copy path", command=lambda: self._copy(str(f)))
        m.tk_popup(event.x_root, event.y_root)
        m.grab_release()

    def _structure(self, iid: str, op: str):
        """Add or remove a light or an entry of the row's file (undoable; nothing is written until Save)."""
        jfile, match = self._all_matches[int(iid)]
        data = self._get_data(jfile) if self._get_data else None
        ei, li = match["entry_index"], match["lights_index"]
        if not isinstance(data, list) or not (0 <= ei < len(data)) or not isinstance(data[ei], dict):
            return
        entry = data[ei]
        lights = entry.get("lights")
        name = match["matched_value"] or "(none)"
        if op in ("del_light", "del_entry"):
            what = (f"light {li} of {name}" if op == "del_light" else
                    f"the whole entry {name} ({len(lights) if isinstance(lights, list) else 0} light(s))")
            if not messagebox.askyesno("Delete", f"Delete {what} from {jfile.name}?\n\n"
                                                 "Ctrl+Z brings it back; nothing is written until you save.",
                                       parent=self):
                return
        if op == "dup_light" and isinstance(lights, list) and 0 <= li < len(lights):
            lights.insert(li + 1, copy.deepcopy(lights[li]))
            msg = f"Duplicated light {li} of {name} (the copy is light {li + 1})"
        elif op == "del_light" and isinstance(lights, list) and 0 <= li < len(lights):
            del lights[li]
            msg = f"Deleted light {li} of {name}"
        elif op == "dup_entry":
            data.insert(ei + 1, copy.deepcopy(entry))
            msg = f"Duplicated entry {name} (the copy is entry {ei + 1})"
        elif op == "del_entry":
            del data[ei]
            msg = f"Deleted entry {name}"
        else:
            return
        self._on_mark_unsaved(jfile)
        if self._on_structure:
            self._on_structure(jfile)
        self._on_log("OK", msg + f' in "{jfile.name}". Ctrl+Z undoes it.')

    def refresh_view(self):
        """The rows again from the loaded data (after an undo or a change to the file's structure)."""
        sel = self._files.selection()
        if sel and sel[0] in self._file_paths:
            self._on_file_select()
        elif self._rerun_search:
            self._rerun_search()

    def _pick_color(self):
        cur = self._x_fields["color"].get().strip()
        init = None
        try:
            v = parse_vec(cur)
            scale = 255.0 if all(-1 <= x <= 1 for x in v) else 1.0
            init = "#%02x%02x%02x" % tuple(int(max(0, min(255, round(abs(x) * scale)))) for x in v)
        except ValueError:
            pass
        rgb, _hex = colorchooser.askcolor(color=init, parent=self, title="Light color")
        if rgb:
            self._x_fields["color"].set(", ".join(str(int(round(c))) for c in rgb))

    def _copy(self, text: str):
        self.clipboard_clear()
        self.clipboard_append(text)
        self._on_log("INFO", f"Copied: {text}")

    def _open_all(self, iid: str, is_open: bool):
        stack = [iid]
        while stack:
            k = stack.pop()
            self._files.item(k, open=is_open)
            stack.extend(self._files.get_children(k))

    def _on_file_select(self, _event=None):
        sel = self._files.selection()
        if not sel or self._browse is None or sel[0] not in self._file_paths:
            return
        matches = self._browse(self._file_paths[sel[0]])
        if matches is None:                       # the editor is busy changing the data
            return
        name = self._files.item(sel[0], "text").split("  (")[0]
        n = len(matches)
        self.show_matches(matches, f"Browsing {name}: {n} light{'s' if n != 1 else ''}",
                          browsing=True)

    def _build_panel(self):
        panel = ctk.CTkFrame(self, fg_color=BG_MID, corner_radius=6)
        panel.pack(side="bottom", fill="x", padx=16, pady=(0, 12))

        self._sel_label = ctk.CTkLabel(panel, text="", font=FONT_LABEL,
                                       text_color=ACCENT, anchor="w")
        self._sel_label.pack(fill="x", padx=12, pady=(8, 0))
        self._info_label = ctk.CTkLabel(panel, text="", font=FONT_SMALL,
                                        text_color=TEXT_DIM, anchor="w")
        self._info_label.pack(fill="x", padx=12)

        row = ctk.CTkFrame(panel, fg_color="transparent")
        row.pack(fill="x", padx=12, pady=(4, 8))
        for c, weight in enumerate((3, 3, 1, 1, 1, 1, 0, 0)):
            row.columnconfigure(c, weight=weight)

        self._f_light  = StringField(row, "Light")
        self._f_ee     = StringField(row, "External Emittance")
        self._f_radius = NumericField(row, "Cutoff / Radius")
        self._f_size   = NumericField(row, "Size")
        self._f_fade   = NumericField(row, "Fade")
        self._f_bias   = NumericField(row, "Shadow Depth Bias")
        self._strings  = (("light", self._f_light),
                          ("externalEmittance", self._f_ee))
        self._numerics = (("cutoff", self._f_radius), ("size", self._f_size),
                          ("fade", self._f_fade),
                          ("shadowDepthBias", self._f_bias))

        for c, field in enumerate((self._f_light, self._f_ee, self._f_radius,
                                   self._f_size, self._f_fade, self._f_bias)):
            field.grid(row=0, column=c, sticky="ew",
                       padx=(0, 8) if c < 5 else (0, 12))
            field.entry.bind("<Return>", lambda _e: self._apply_selected())

        self._apply_btn = themed_button(row, "Apply to Selected",
                                        self._apply_selected, accent=True,
                                        height=30, width=140)
        self._apply_btn.grid(row=0, column=6, sticky="s")
        self._view3d_btn = themed_button(row, "View in 3D", self._view_3d,
                                         height=30, width=100)
        self._view3d_btn.grid(row=0, column=7, sticky="s", padx=(8, 0))

        row2 = ctk.CTkFrame(panel, fg_color="transparent")
        row2.pack(fill="x", padx=12, pady=(0, 8))
        self._x_fields: dict[str, StringField] = {}
        for c, (key, label, _w, _p, _f) in enumerate(EXTRA_FIELDS):
            row2.columnconfigure(c, weight=2 if key in ("points", "whiteList", "blackList") else 1)
            fld = StringField(row2, label)
            fld.grid(row=0, column=c, sticky="ew", padx=(0, 8))
            fld.entry.bind("<Return>", lambda _e: self._apply_selected())
            self._x_fields[key] = fld
        themed_button(row2, "Pick…", self._pick_color, height=30, width=60).grid(
            row=0, column=len(EXTRA_FIELDS), sticky="s")

    # -- Public API (called from the main app) ------------------------------

    def show_matches(self, all_matches: list, summary_text: str, browsing: bool = False):
        self._all_matches = all_matches
        self._summary_label.configure(text=summary_text)
        self._sort_col, self._sort_rev = None, False
        self._update_headings()
        self._populate()
        if browsing:
            self.deiconify()              # the file list keeps the keyboard
        else:
            if self._files.selection():   # a search's rows: no file is selected
                self._files.selection_remove(*self._files.selection())
            self._present()

    def has_matches(self) -> bool:
        return bool(self._all_matches)

    def show_empty(self, message: str):
        self._all_matches = []
        self._summary_label.configure(text=message.replace("\n", " "))
        self._populate()
        self._present()

    def _present(self):
        self.deiconify()
        self.lift()
        self.focus_force()

    # -- Row population (batched) ------------------------------------------

    def _file_text(self, jfile: pathlib.Path) -> str:
        if self._base is None:
            return ""
        try:
            return str(jfile.relative_to(self._base))
        except ValueError:
            return jfile.name

    def _populate(self):
        self._gen += 1
        gen = self._gen
        self._edited.clear()

        target = self._get_target_path()
        self._base = target if (target is not None and target.is_dir()) else None
        shown = [c[0] for c in _RESULT_COLUMNS
                 if c[0] != "file" or self._base is not None]
        self._tree.configure(displaycolumns=shown)

        children = self._tree.get_children("")
        for i in range(0, len(children), 1000):
            self._tree.delete(*children[i:i + 1000])
        self._progress_label.configure(text="")
        self._refresh_panel()
        self._insert_batch(gen, 0)

    def _insert_batch(self, gen: int, start: int):
        if gen != self._gen:              # superseded by a newer search / closed
            return
        n = len(self._all_matches)
        end = min(start + self.CHUNK, n)
        for i in range(start, end):
            jfile, match = self._all_matches[i]
            iid = str(i)
            self._tree.insert(
                "", "end", iid=iid,
                values=_row_values(match, self._file_text(jfile)),
                tags=("edited",) if iid in self._edited else ())
        if end < n:
            self._progress_label.configure(text=f"Loading rows… {end}/{n}")
            self.after(1, self._insert_batch, gen, end)
        else:
            self._progress_label.configure(text="")
            self._apply_sort()            # keep a sort chosen mid-load

    # -- Sorting ------------------------------------------------------------

    def _sort_by(self, col: str):
        self._sort_rev = (self._sort_col == col) and not self._sort_rev
        self._sort_col = col
        self._update_headings()
        self._apply_sort()

    def _update_headings(self):
        for cid, head, *_ in _RESULT_COLUMNS:
            arrow = ""
            if cid == self._sort_col:
                arrow = "  ▼" if self._sort_rev else "  ▲"
            self._tree.heading(cid, text=head + arrow)

    def _apply_sort(self):
        col = self._sort_col
        if col is None:
            return
        numeric = col in _NUMERIC_COLS
        present, blank = [], []
        for iid in self._tree.get_children(""):
            raw = self._tree.set(iid, col)
            if numeric:
                try:
                    present.append((float(raw), iid))
                except ValueError:
                    blank.append(iid)     # empty / "–" always sort last
            else:
                present.append((raw.lower(), iid))
        present.sort(key=lambda t: t[0], reverse=self._sort_rev)
        for pos, iid in enumerate([iid for _k, iid in present] + blank):
            self._tree.move(iid, "", pos)

    # -- Selection / edit panel ---------------------------------------------

    def _select_all(self, _event=None):
        self._tree.selection_set(self._tree.get_children(""))
        return "break"

    def _on_double_click(self, event):
        if self._tree.identify_region(event.x, event.y) == "cell":
            self._f_light.entry.focus_set()

    def _view_3d(self):
        """Show the focused (or first selected) row's entry in the 3D viewer."""
        sel = self._tree.selection()
        if not sel or self._on_view_3d is None:
            return
        focus = self._tree.focus()
        iid = focus if focus in sel else sel[0]
        jfile, match = self._all_matches[int(iid)]
        self._on_view_3d(jfile, match["entry_index"], match["lights_index"])

    def select_match(self, path: str, entry_index: int, lights_index: int) -> bool:
        """Select the row of a light picked in the 3D viewer (if it is in these results)."""
        for i, (jfile, match) in enumerate(self._all_matches):
            if (str(jfile) == path and match["entry_index"] == entry_index
                    and match["lights_index"] == lights_index):
                iid = str(i)
                if self._tree.exists(iid):
                    self._tree.selection_set(iid)
                    self._tree.focus(iid)
                    self._tree.see(iid)
                    return True
        return False

    def _clear_fields(self):
        for sf in self._x_fields.values():
            sf.set("")
        for _k, sf in self._strings:
            sf.set("")
        for _k, nf in self._numerics:
            nf.set("")

    def _refresh_panel(self):
        sel = self._tree.selection()
        for _k, nf in self._numerics:
            nf.enable()                   # also clears any error / N/A note
        for _k, sf in self._strings:
            sf.enable()
        for sf in self._x_fields.values():
            sf.enable()
        self._f_radius.set_label("Cutoff / Radius")
        self._apply_btn.configure(state="normal" if sel else "disabled")
        self._view3d_btn.configure(state="normal" if sel else "disabled")

        if not sel:
            self._sel_label.configure(
                text="Select a row to edit it   ·   Ctrl/Shift-click or "
                     "Ctrl+A to select several   ·   click a heading to sort")
            self._info_label.configure(text="")
            self._clear_fields()
            return
        if len(sel) > 1:
            self._sel_label.configure(
                text=f"{len(sel)} rows selected   ·   only non-blank fields "
                     "are written to all of them")
            self._info_label.configure(text="")
            self._clear_fields()
            return

        jfile, match = self._all_matches[int(sel[0])]
        lights = match["lights_entry"]
        data = lights.get("data")
        if not isinstance(data, dict):
            data = {}
        use_radius = resolve_radius_key(data) == "radius"

        where = f"   ·   {self._file_text(jfile)}" if self._base is not None else ""
        self._sel_label.configure(
            text=f"{match['matched_value'] or '(none)'}   ·   "
                 f"lights[{match['lights_index']}]{where}")

        notes = [_list_preview("whiteList", lights.get("whiteList"), False),
                 _list_preview("blackList", lights.get("blackList"), True)]
        self._f_light.set(_fmt_cell(data.get("light")))
        if "externalEmittance" in data:
            self._f_ee.set(_fmt_cell(data.get("externalEmittance")))
        else:
            self._f_ee.set("")
            self._f_ee.disable()
            notes.append("externalEmittance not present in this entry")
        self._f_radius.set_label("Radius" if use_radius else "Cutoff")
        self._f_radius.set(data.get("radius" if use_radius else "cutoff"))
        if use_radius:
            self._f_size.set("")
            self._f_size.disable("N/A for radius entries")
        else:
            self._f_size.set(data.get("size"))
        self._f_fade.set(data.get("fade"))
        self._f_bias.set(data.get("shadowDepthBias"))
        self._x_shown = {}
        for key, _label, where, _parse, fmt in EXTRA_FIELDS:
            src = lights if where == "entry" else data
            self._x_shown[key] = fmt(src.get(key))
            self._x_fields[key].set(self._x_shown[key])
        if isinstance(lights.get("nodes"), list) and "points" not in lights:
            self._x_fields["points"].set("")
            self._x_fields["points"].disable("placed by nodes")
        self._info_label.configure(text="   ·   ".join(n for n in notes if n))

    # -- Applying edits -----------------------------------------------------

    def _refresh_row(self, iid: str):
        jfile, match = self._all_matches[int(iid)]
        self._edited.add(iid)
        if self._tree.exists(iid):        # not yet inserted if still loading
            self._tree.item(
                iid, values=_row_values(match, self._file_text(jfile)),
                tags=("edited",))

    def _apply_selected(self):
        sel = self._tree.selection()
        if not sel:
            return
        for _k, nf in self._numerics:
            nf.clear_error()

        numeric_rules: dict[str, dict] = {}
        ok = True
        for key, nf in self._numerics:
            if nf.is_disabled:
                continue
            valid, val = nf.get_float()
            if not valid:
                ok = False
            elif val is not None:
                numeric_rules[key] = {"mode": "set", "value": val}
        if not ok:
            self._on_log("ERROR", "Fix numeric field errors before applying.")
            return

        string_values: dict[str, str] = {}
        for key, sf in self._strings:
            if sf.is_disabled:
                continue
            val = sf.get().strip()
            if val:
                string_values[key] = val

        extras: dict = {}
        for key, label, _where, parse, _fmt in EXTRA_FIELDS:
            fld = self._x_fields[key]
            raw = fld.get().strip()
            if fld.is_disabled or (not raw and key not in ("whiteList", "blackList")):
                continue
            if not raw and len(sel) > 1:
                continue                    # several rows: blank means unchanged
            if len(sel) == 1 and raw == getattr(self, "_x_shown", {}).get(key):
                continue                    # left as shown: the file's own text is kept
            try:
                extras[key] = parse(raw) if raw else []
            except ValueError as e:
                self._on_log("ERROR", f"{label.split('  ')[0]}: {e}")
                return
        if len(sel) == 1:
            # one row: a list field emptied clears it only when it had something
            _jf, m0 = self._all_matches[int(sel[0])]
            for key in ("whiteList", "blackList"):
                if key in extras and not extras[key] and key not in m0["lights_entry"]:
                    del extras[key]

        if not numeric_rules and not string_values and not extras:
            self._on_log("INFO", "No changes detected — fields are blank.")
            return

        files: set[pathlib.Path] = set()
        changed_rows = 0
        last_changed: dict = {}
        for iid in sel:
            jfile, match = self._all_matches[int(iid)]
            changed = apply_rules_to_entry(match["lights_entry"],
                                           numeric_rules, string_values)
            changed.update(apply_extras(match["lights_entry"], extras))
            if changed:
                changed_rows += 1
                last_changed = changed
                files.add(jfile)
                self._refresh_row(iid)

        if not changed_rows:
            self._on_log("INFO", "No changes detected — fields match existing "
                                 "values or are blank.")
            return

        for path in files:
            self._on_mark_unsaved(path)
        if len(sel) == 1:
            _jfile, match = self._all_matches[int(sel[0])]
            detail = ", ".join(f"{k}={v}" for k, v in last_changed.items())
            self._on_log("OK", f"Updated {match['matched_value']} "
                               f"lights[{match['lights_index']}]: {detail}")
        else:
            self._on_log("OK", f"Updated {changed_rows} of {len(sel)} selected "
                               f"entries across {len(files)} file"
                               f"{'s' if len(files) != 1 else ''}.")
        self._refresh_panel()

    # -- Bulk rule apply (from the main window's rule builder) --------------

    def apply_rules(self, numeric_rules: dict, string_values: dict):
        if not self._all_matches:
            return
        affected_files: set[pathlib.Path] = set()
        total_changed = 0

        for i, (jfile, match) in enumerate(self._all_matches):
            if apply_rules_to_entry(match["lights_entry"],
                                    numeric_rules, string_values):
                total_changed += 1
                affected_files.add(jfile)
                self._refresh_row(str(i))     # in-place: no table rebuild

        for path in affected_files:
            self._on_mark_unsaved(path)
        self._refresh_panel()

        rule_count = len(numeric_rules) + len(string_values)
        self._on_log("OK",
                     f"Bulk rules applied ({rule_count} rule{'s' if rule_count != 1 else ''}): "
                     f"updated {total_changed} of {len(self._all_matches)} entries.")


# -- Main Application -----------------------------------------------------------

class LightPlacerApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Light Placer Editor")
        self.geometry("820x960")
        self.minsize(700, 740)
        self.configure(fg_color=BG_DEEP)

        self._target_path:  pathlib.Path | None = None
        self._json_files:   list[pathlib.Path]  = []
        self._loaded_data:  dict[pathlib.Path, list] = {}
        self._loaded_fmt:   dict[pathlib.Path, dict] = {}
        self._loaded_enc:   dict[pathlib.Path, str]  = {}
        self._index:        dict[pathlib.Path, list] = {}   # per-file search index
        self._index_epoch:  int = 0     # bumped on every edit; guards stale index merges
        self._unsaved:      set[pathlib.Path]   = set()
        self._last_dir:     str = ""
        self._results_win:  ResultsWindow | None = None
        self._busy:         bool = False            # a background task is running
        # undo / redo: each step is {file: its text before}; the texts are compact JSON
        self._undo:         list[dict] = []
        self._redo:         list[dict] = []
        self._snap:         dict[pathlib.Path, str] = {}   # each file's text as last recorded
        self._saved_text:   dict[pathlib.Path, str] = {}   # each file's text as on disk
        self._undo_group:   dict | None = None
        self._save_refresh_pending: bool = False

        self._viewer = ViewerLink(self, get_files=lambda: dict(self._loaded_data),
                                  get_settings=self._viewer_settings,
                                  on_event=self._on_viewer_event)
        self._viewer.can_flush = lambda: not self._busy
        self._viewer_last: tuple | None = None

        self._build_ui()
        self._restore_last_path()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        for seq, fn in (("<Control-z>", self._do_undo), ("<Control-y>", self._do_redo),
                        ("<Control-Shift-Z>", self._do_redo)):
            self.bind(seq, lambda e, fn=fn: _unless_typing(e, fn))

    # -- Config persistence -------------------------------------------------

    def _load_config(self) -> dict:
        try:
            return json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_config(self, key: str, value):
        cfg = self._load_config()
        cfg[key] = value
        try:
            _CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        except Exception:
            pass  # non-fatal; silently skip if home dir is unwritable

    def _restore_last_path(self):
        cfg = self._load_config()
        last = cfg.get("last_path", "")
        if last:
            p = pathlib.Path(last)
            if p.exists():
                self._log("INFO", f'Restoring last path: "{p}"')
                self._set_target(p)

    # -- UI construction ----------------------------------------------------

    def _build_ui(self):
        # title bar -- Save All lives here so it is always visible
        title_bar = ctk.CTkFrame(self, fg_color=BG_MID, corner_radius=0, height=48)
        title_bar.pack(fill="x")
        title_bar.pack_propagate(False)
        ctk.CTkLabel(title_bar, text="⚡  Light Placer Editor",
                     font=FONT_TITLE, text_color=ACCENT).pack(side="left", padx=20)
        ctk.CTkLabel(title_bar, text="By Laminin · A Light Placer JSON tool",
                     font=FONT_SMALL, text_color=TEXT_DIM).pack(side="left")
        self._save_all_btn = ctk.CTkButton(
            title_bar, text="Save All Files", font=FONT_BUTTON,
            fg_color=BG_SURFACE, hover_color=BG_SURFACE, text_color=TEXT_DIM,
            corner_radius=4, height=30, width=140,
            command=self._save_all, state="disabled")
        self._save_all_btn.pack(side="right", padx=16)
        self._redo_btn = ctk.CTkButton(title_bar, text="Redo", font=FONT_BUTTON, fg_color=BG_SURFACE,
                                       hover_color=BG_SURFACE, text_color=TEXT_DIM, corner_radius=4,
                                       height=30, width=60, command=self._do_redo, state="disabled")
        self._redo_btn.pack(side="right", padx=(0, 6))
        self._undo_btn = ctk.CTkButton(title_bar, text="Undo", font=FONT_BUTTON, fg_color=BG_SURFACE,
                                       hover_color=BG_SURFACE, text_color=TEXT_DIM, corner_radius=4,
                                       height=30, width=60, command=self._do_undo, state="disabled")
        self._undo_btn.pack(side="right", padx=(0, 6))
        # background-task status ("Loading files… 120/800"), left of the save button
        self._status_label = ctk.CTkLabel(title_bar, text="", font=FONT_SMALL,
                                          text_color=ACCENT)
        self._status_label.pack(side="right", padx=(0, 4))

        # source: one row
        src = self._section("SOURCE  —  file or directory")
        self._file_count_label = ctk.CTkLabel(src.section_header, text="",
                                              font=FONT_SMALL, text_color=TEXT_DIM)
        self._file_count_label.pack(side="right")

        path_row = ctk.CTkFrame(src, fg_color="transparent")
        path_row.pack(fill="x")
        self._path_var = tk.StringVar()
        self._path_entry = themed_entry(
            path_row, self._path_var,
            placeholder_text="Paste or type a file / directory path here…")
        self._path_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self._path_entry.bind("<Return>", lambda _: self._load_from_typed_path())
        themed_button(path_row, "Load", self._load_from_typed_path,
                      width=56, height=30).pack(side="left", padx=(0, 6))
        themed_button(path_row, "File…", self._browse_file,
                      width=64, height=30).pack(side="left", padx=(0, 6))
        themed_button(path_row, "Directory…", self._browse_dir,
                      width=96, height=30).pack(side="left")

        # 3D viewer: where the game data comes from, and the button that opens it
        v3d = self._section("3D VIEWER  —  game data for meshes, textures and LIGH records",
                            hint="Auto = the MO2 instance or Data folder the loaded files are in")
        cfg = self._load_config()
        v3d_row = ctk.CTkFrame(v3d, fg_color="transparent")
        v3d_row.pack(fill="x")
        self._v3d_mode_var = tk.StringVar(value={"mo2": "MO2 instance", "data": "Data folder"}
                                          .get(cfg.get("viewer_source"), "Auto"))
        themed_option_menu(v3d_row, ["Auto", "MO2 instance", "Data folder"], self._v3d_mode_var,
                           command=self._on_v3d_mode_change, width=120,
                           height=30).pack(side="left", padx=(0, 8))
        self._v3d_path_var = tk.StringVar(value=cfg.get("viewer_path", ""))
        self._v3d_path_entry = themed_entry(
            v3d_row, self._v3d_path_var,
            placeholder_text="ModOrganizer.ini, or the game's Data folder")
        self._v3d_path_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self._v3d_browse_btn = themed_button(v3d_row, "Browse…", self._browse_v3d,
                                             width=76, height=30)
        self._v3d_browse_btn.pack(side="left", padx=(0, 8))
        ctk.CTkLabel(v3d_row, text="Profile", font=FONT_SMALL,
                     text_color=TEXT_DIM).pack(side="left", padx=(0, 4))
        self._v3d_profile_var = tk.StringVar(value=cfg.get("viewer_profile", ""))
        self._v3d_profile_entry = themed_entry(v3d_row, self._v3d_profile_var, width=110,
                                               placeholder_text="MO2's own")
        self._v3d_profile_entry.pack(side="left", padx=(0, 8))
        themed_button(v3d_row, "Open 3D Viewer", self._open_viewer, accent=True,
                      width=130, height=30).pack(side="left")
        for var in (self._v3d_path_var, self._v3d_profile_var):
            var.trace_add("write", lambda *_: self._v3d_settings_edited())
        self._v3d_save_job = None
        self._on_v3d_mode_change()

        # search (results summary lives in the header, results button on the input row)
        srch = self._section("SEARCH")
        self._results_summary_label = ctk.CTkLabel(
            srch.section_header,
            text="Search results open in a separate window.",
            font=FONT_SMALL, text_color=TEXT_DIM)
        self._results_summary_label.pack(side="right")

        search_input_row = ctk.CTkFrame(srch, fg_color="transparent")
        search_input_row.pack(fill="x")

        self._search_mode_var = tk.StringVar(value="ID / Mesh Path")
        themed_option_menu(
            search_input_row, ["ID / Mesh Path", "Light Type"], self._search_mode_var,
            command=self._on_search_mode_change,
            width=130, height=30).pack(side="left", padx=(0, 8))

        self._search_var = tk.StringVar()
        self._search_entry = themed_entry(
            search_input_row, self._search_var,
            placeholder_text="Model path or EditorID  (case-insensitive)  e.g.  clutter\\common\\torchpermanent01.nif")
        self._search_entry.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self._search_entry.bind("<Return>", lambda _: self._do_search())

        themed_button(search_input_row, "Search", self._do_search,
                      accent=True, height=30, width=76).pack(side="left", padx=(0, 6))
        themed_button(search_input_row, "Results…", self._show_results_window,
                      height=30, width=84).pack(side="left", padx=(0, 6))
        themed_button(search_input_row, "Browse Files…", self._browse_files,
                      height=30, width=110).pack(side="left")

        filter_row = ctk.CTkFrame(srch, fg_color="transparent")
        filter_row.pack(fill="x", pady=(6, 0))

        def make_filter(parent, label: str, placeholder: str):
            enabled = tk.BooleanVar(value=False)
            text    = tk.StringVar()
            col = ctk.CTkFrame(parent, fg_color="transparent")
            col.pack(side="left", fill="x", expand=True, padx=(0, 8))
            ctk.CTkLabel(col, text=label, font=FONT_SMALL,
                         text_color=TEXT_DIM).pack(side="left", padx=(0, 4))
            entry = themed_entry(col, text, placeholder_text=placeholder, height=28)
            entry.pack(side="left", fill="x", expand=True)
            entry.bind("<Return>", lambda _: self._do_search())
            text.trace_add("write", lambda *_: enabled.set(bool(text.get().strip())))
            return enabled, text, col

        self._filter_wl_on, self._filter_wl_var, _                  = make_filter(filter_row, "Whitelist", "contains…")
        self._filter_bl_on, self._filter_bl_var, _                  = make_filter(filter_row, "Blacklist", "contains…")
        self._filter_lt_on, self._filter_lt_var, self._filter_lt_col = make_filter(filter_row, "Light type", "contains…")

        self._filter_shadow_col = ctk.CTkFrame(filter_row, fg_color="transparent")
        self._filter_shadow_col.pack(side="left")
        self._filter_shadow_on = tk.BooleanVar(value=False)
        ctk.CTkCheckBox(self._filter_shadow_col, text="Shadow only",
                        variable=self._filter_shadow_on,
                        font=FONT_LABEL, text_color=TEXT_DIM,
                        fg_color=ACCENT, hover_color=ACCENT_DIM,
                        checkmark_color="#0f0f14",
                        border_color=BORDER, width=18, height=18).pack(side="left")

        # apply-to-all rule builder
        bulk = self._section(
            "APPLY TO ALL",
            hint="Applies to every row in the Lights window (a search or a browsed file)  ·  Off / blank = unchanged")
        self._bulk_edit_bar = AdvancedBulkEditBar(bulk, on_apply=self._apply_bulk_rules)
        self._bulk_edit_bar.pack(fill="x")

        # add / edit / delete formIDs or models across all loaded files
        id_in = self._section(
            "EDIT FORMIDS / MODELS / NODES",
            hint="All loaded files  ·  exact match  ·  stays in memory until Save All")

        def _seg(parent, values, var, command):
            return ctk.CTkSegmentedButton(
                parent, values=values, variable=var, command=command,
                font=FONT_SMALL, fg_color=BG_SURFACE,
                selected_color=ACCENT_DIM, selected_hover_color=ACCENT,
                unselected_color=BG_SURFACE, unselected_hover_color=BG_DEEP,
                text_color=TEXT_MAIN, height=26)

        id_top = ctk.CTkFrame(id_in, fg_color="transparent")
        id_top.pack(fill="x")
        self._id_key_var = tk.StringVar(value="FormID")
        _seg(id_top, ["FormID", "Model", "Node"], self._id_key_var,
             self._on_id_edit_mode_change).pack(side="left", padx=(0, 8))
        self._id_action_var = tk.StringVar(value="Add")
        _seg(id_top, ["Add", "Edit", "Delete"], self._id_action_var,
             self._on_id_edit_mode_change).pack(side="left")
        themed_button(id_top, "Apply to All Files", self._do_id_edit,
                      accent=True, height=28, width=150).pack(side="right")

        id_fields = ctk.CTkFrame(id_in, fg_color="transparent")
        id_fields.pack(fill="x", pady=(6, 0))
        id_fields.columnconfigure(1, weight=1)
        id_fields.columnconfigure(3, weight=1)
        self._id_find_lbl = ctk.CTkLabel(id_fields, text="Find", font=FONT_SMALL,
                                         text_color=TEXT_DIM)
        self._id_find_lbl.grid(row=0, column=0, padx=(0, 4))
        self._id_find_var = tk.StringVar()
        self._id_find_entry = themed_entry(id_fields, self._id_find_var)
        self._id_find_entry.grid(row=0, column=1, sticky="ew", padx=(0, 10))
        self._id_new_lbl = ctk.CTkLabel(id_fields, text="Add", font=FONT_SMALL,
                                        text_color=TEXT_DIM)
        self._id_new_lbl.grid(row=0, column=2, padx=(0, 4))
        self._id_new_var = tk.StringVar()
        self._id_new_entry = themed_entry(id_fields, self._id_new_var)
        self._id_new_entry.grid(row=0, column=3, sticky="ew")
        self._on_id_edit_mode_change()

        # log
        log_hdr = ctk.CTkFrame(self, fg_color="transparent")
        log_hdr.pack(fill="x", padx=16, pady=(8, 0))
        ctk.CTkLabel(log_hdr, text="LOG", font=("Consolas", 11, "bold"),
                     text_color=TEXT_DIM).pack(side="left")
        ctk.CTkButton(log_hdr, text="Clear", font=FONT_SMALL,
                      fg_color="transparent", hover_color=BG_SURFACE,
                      text_color=TEXT_DIM, corner_radius=4,
                      height=20, width=50,
                      command=self._clear_log).pack(side="right")

        log_frame = ctk.CTkFrame(self, fg_color=BG_MID, corner_radius=6, height=170)
        log_frame.pack(fill="both", expand=True, padx=16, pady=(2, 10))
        log_frame.pack_propagate(False)

        self._log_text = tk.Text(
            log_frame,
            bg=BG_MID, fg=TEXT_DIM,
            font=FONT_LOG,
            relief="flat", bd=0,
            state="disabled",
            wrap="word",
            height=9,
            insertbackground=TEXT_MAIN,
            selectbackground=ACCENT_DIM)
        self._log_text.pack(fill="both", expand=True, padx=8, pady=4)

        self._log_text.tag_config("OK",    foreground=TEXT_OK)
        self._log_text.tag_config("ERROR", foreground=TEXT_ERR)
        self._log_text.tag_config("WARN",  foreground=TEXT_WARN)
        self._log_text.tag_config("INFO",  foreground=TEXT_DIM)
        self._log_text.tag_config("ts",    foreground="#444458")

    def _section(self, title: str, hint: str = "") -> ctk.CTkFrame:
        outer = ctk.CTkFrame(self, fg_color="transparent")
        outer.pack(fill="x", padx=16, pady=(8, 0))
        hdr = ctk.CTkFrame(outer, fg_color="transparent")
        hdr.pack(fill="x")
        ctk.CTkLabel(hdr, text=title, font=("Consolas", 11, "bold"),
                     text_color=TEXT_DIM).pack(side="left")
        if hint:
            ctk.CTkLabel(hdr, text=hint, font=FONT_SMALL,
                         text_color=TEXT_DIM).pack(side="right")
        ctk.CTkFrame(outer, fg_color=BORDER, height=1).pack(fill="x", pady=(2, 4))
        content = ctk.CTkFrame(outer, fg_color=BG_MID, corner_radius=6)
        content.pack(fill="x")
        inner = ctk.CTkFrame(content, fg_color="transparent")
        inner.pack(fill="x", padx=12, pady=8)
        inner.section_header = hdr      # lets callers add status text to the header
        return inner

    # -- 3D viewer ----------------------------------------------------------

    def _viewer_settings(self) -> dict:
        mode = self._v3d_mode_var.get()
        path = self._v3d_path_var.get().strip()
        profile = self._v3d_profile_var.get().strip()
        if mode == "MO2 instance" and path:
            return {"mo2_ini": path, "mo2_profile": profile}
        if mode == "Data folder" and path:
            return {"data_dir": path}
        return {"mo2_profile": profile} if profile else {}

    def _on_v3d_mode_change(self, _value=None):
        auto = self._v3d_mode_var.get() == "Auto"
        state = "disabled" if auto else "normal"
        self._v3d_path_entry.configure(state=state,
                                       fg_color=BG_DEEP if auto else BG_SURFACE,
                                       border_color=BG_DEEP if auto else BORDER)
        self._v3d_browse_btn.configure(state=state)
        is_data = self._v3d_mode_var.get() == "Data folder"
        self._v3d_profile_entry.configure(state="disabled" if is_data else "normal",
                                          fg_color=BG_DEEP if is_data else BG_SURFACE)
        self._v3d_settings_edited()

    def _browse_v3d(self):
        if self._v3d_mode_var.get() == "MO2 instance":
            p = filedialog.askopenfilename(title="Select ModOrganizer.ini",
                                           filetypes=[("ModOrganizer.ini", "ModOrganizer.ini"),
                                                      ("INI files", "*.ini")])
        else:
            p = filedialog.askdirectory(title="Select the game's Data folder")
        if p:
            self._v3d_path_var.set(os.path.normpath(p))

    def _v3d_settings_edited(self):
        # saved and passed on once typing stops
        if getattr(self, "_v3d_save_job", None) is not None:
            self.after_cancel(self._v3d_save_job)
        self._v3d_save_job = self.after(600, self._v3d_settings_commit)

    def _v3d_settings_commit(self):
        self._v3d_save_job = None
        mode = {"MO2 instance": "mo2", "Data folder": "data"}.get(self._v3d_mode_var.get(), "auto")
        cfg = self._load_config()
        cfg.update({"viewer_source": mode, "viewer_path": self._v3d_path_var.get().strip(),
                    "viewer_profile": self._v3d_profile_var.get().strip()})
        try:
            _CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        except Exception:
            pass
        self._viewer.settings_changed()

    def _first_entry_to_show(self):
        """What 'Open 3D Viewer' shows: the selected search result, else the first result,
        else the first entry with lights in the loaded files."""
        win = self._results_win
        if win is not None and win.winfo_exists() and win.has_matches():
            sel = win._tree.selection()
            focus = win._tree.focus()
            iid = focus if focus in sel else (sel[0] if sel else str(0))
            if not win._tree.exists(iid):
                iid = str(0)
            jfile, match = win._all_matches[int(iid)]
            return jfile, match["entry_index"], match["lights_index"]
        for jfile in self._json_files:
            data = self._loaded_data.get(jfile)
            if not isinstance(data, list):
                continue
            for ei, entry in enumerate(data):
                if (isinstance(entry, dict) and entry.get("lights")
                        and (entry.get("models") or entry.get("formIDs") or entry.get("visualEffects"))):
                    return jfile, ei, 0
        return None

    def _open_viewer(self):
        if not self._viewer.start():
            return
        self._viewer.opened = True
        pick = self._first_entry_to_show()
        if pick is None:
            self._log("INFO", "3D viewer opened. Load a Light Placer file or folder to see its lights.")
            self._viewer._let_viewer_come_forward()
            self._viewer.send({"cmd": "raise"})
            return
        self._view_in_3d(*pick)
        self._log("INFO", f'3D viewer: showing "{pick[0].name}" entry {pick[1]}. In the viewer, '
                          "Up / Down steps through the file's entries; in the search results, "
                          "'View in 3D' (F3) shows the row you pick.")

    def _view_in_3d(self, jfile, entry_index, lights_index):
        self._viewer_last = (str(jfile), entry_index, lights_index)
        self._viewer.show(jfile, entry_index, lights_index)

    def _on_viewer_event(self, msg: dict):
        ev = msg.get("event")
        if ev == "picked":
            self._viewer_last = (msg.get("path"), msg.get("entry"), msg.get("light"))
            win = self._results_win
            found = False
            if win is not None and win.winfo_exists():
                found = win.select_match(msg.get("path"), msg.get("entry"), msg.get("light"))
            if not found and msg.get("open"):
                self._open_picked(msg.get("path"), msg.get("entry"), msg.get("light"))
        elif ev == "status":
            if not self._viewer.opened:
                return                     # a warm start reads quietly until the viewer is opened
            # the viewer's progress in the title bar; results and problems in the log
            text = str(msg.get("text", ""))
            if not self._busy:
                self._set_status("3D: " + text[:70])
            if msg.get("view"):
                self._log("OK" if not msg.get("problems") else "WARN", "3D viewer: " + text)
                for p in (msg.get("problems") or [])[:4]:
                    self._log("WARN", "3D viewer: " + str(p))
            elif text.startswith(("Error", "No game data", "Could not")):
                self._log("ERROR", "3D viewer: " + text)
            elif text.startswith("Load order read"):
                self._log("INFO", "3D viewer: " + text)
        elif ev == "moved":
            self._apply_move(msg)
        elif ev == "undo":
            self._do_undo()
        elif ev == "redo":
            self._do_redo()
        elif ev == "hidden":
            self._viewer.opened = False
            if not self._busy:
                self._set_status("")
        elif ev == "ready":
            if self._viewer.opened:
                self._log("INFO", "3D viewer opened.")
        elif ev == "error":
            self._log("ERROR", msg.get("text", "3D viewer error"))
        elif ev == "closed":
            was_open = self._viewer.opened
            self._viewer.opened = False
            self._viewer_last = None
            if not self._busy:
                self._set_status("")
            tail = ""
            try:
                with open(viewer_log_path(), "rb") as f:
                    f.seek(getattr(self._viewer, "log_start", 0))   # only this run's lines
                    tail = f.read().decode("utf-8", "replace")[-600:].strip()
            except OSError:
                pass
            if was_open or tail:
                self._log("WARN", "3D viewer closed." + (" Its last words: " + tail if tail else ""))

    def _open_picked(self, path, entry, light, tries=0):
        """An object clicked in the 3D viewer: its file opens in the Lights window with its row selected."""
        if not path or self._busy:
            return
        p = next((f for f in self._json_files if str(f) == path), None)
        if p is None:
            self._log("WARN", f'3D viewer: "{path}" is not among the loaded files.')
            return
        win = self._get_results_window()
        if tries == 0:
            win.refresh_files()
            win.select_file_node("f:" + str(p))
            win.deiconify()
            self._log("INFO", f'3D viewer: opened "{p.name}" entry {entry} for the object you clicked.')
        if win.select_match(path, entry, light if light is not None else 0):
            return
        if tries < 40:                     # rows go in a batch at a time; try again shortly
            self.after(50, self._open_picked, path, entry, light, tries + 1)

    # -- Logging ------------------------------------------------------------

    def _log(self, level: str, message: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self._log_text.configure(state="normal")
        self._log_text.insert("end", f"[{ts}] ", "ts")
        self._log_text.insert("end", f"{level}: ", level)
        self._log_text.insert("end", message + "\n", level)
        self._log_text.see("end")
        self._log_text.configure(state="disabled")

    def _clear_log(self):
        self._log_text.configure(state="normal")
        self._log_text.delete("1.0", "end")
        self._log_text.configure(state="disabled")

    # -- Background tasks ---------------------------------------------------
    # Heavy work (directory scan, JSON parsing, index building, searching,
    # bulk id edits) runs in one worker thread. Tk is never touched from that
    # thread: it reports back through a queue that the main thread polls.
    # Only one task runs at a time (self._busy), which also means the worker
    # is the only code touching the loaded data while it runs.

    def _set_status(self, text: str):
        self._status_label.configure(text=text)

    def _run_task(self, label: str, work, on_done) -> bool:
        """work(progress) runs in a thread; on_done(result) runs on the Tk
        thread. Returns False (and logs) if another task is still running."""
        if self._busy:
            self._log("WARN", "Still working on the previous task — try again in a moment.")
            return False
        self._busy = True
        self._set_status(label)
        q: queue.Queue = queue.Queue()

        def runner():
            try:
                q.put(("done", work(lambda msg: q.put(("progress", msg)))))
            except Exception as e:      # noqa: BLE001 - reported to the log
                q.put(("error", e))

        threading.Thread(target=runner, daemon=True).start()
        self.after(40, self._poll_task, q, on_done)
        return True

    def _poll_task(self, q: queue.Queue, on_done):
        finished = None
        try:
            while True:
                kind, payload = q.get_nowait()
                if kind == "progress":
                    self._set_status(payload)
                else:
                    finished = (kind, payload)
                    break
        except queue.Empty:
            pass

        if finished is None:
            self.after(40, self._poll_task, q, on_done)
            return

        self._busy = False
        self._set_status("")
        kind, payload = finished
        try:
            if kind == "error":
                self._log("ERROR", f"Background task failed: {payload}")
            else:
                on_done(payload)
        except Exception as e:          # noqa: BLE001 - windowed exe has no console
            self._log("ERROR", f"Unexpected error: {e}")

    # -- Path / file loading ------------------------------------------------

    def _browse_file(self):
        kwargs = {"title": "Select a Light Placer JSON file",
                  "filetypes": [("JSON files", "*.json"), ("All files", "*.*")]}
        if self._last_dir:
            kwargs["initialdir"] = self._last_dir
        path = filedialog.askopenfilename(**kwargs)
        if path:
            p = pathlib.Path(path)
            self._last_dir = str(p.parent)
            self._set_target(p)

    def _browse_dir(self):
        kwargs = {"title": "Select a directory containing JSON files"}
        if self._last_dir:
            kwargs["initialdir"] = self._last_dir
        path = filedialog.askdirectory(**kwargs)
        if path:
            p = pathlib.Path(path)
            self._last_dir = str(p)
            self._set_target(p)

    def _load_from_typed_path(self):
        raw = self._path_var.get().strip()
        if not raw:
            self._log("WARN", "No path entered.")
            return
        p = pathlib.Path(raw)
        if not p.exists():
            self._log("ERROR", f'Path does not exist: "{raw}"')
            return
        self._set_target(p)

    def _resolve_unsaved(self, action: str, incomplete_prompt: str) -> bool:
        """If there are unsaved edits, ask what to do. Returns True when it is
        safe to carry on (nothing pending, saved, or the user chose to discard)."""
        if not self._unsaved:
            return True
        n = len(self._unsaved)
        response = messagebox.askyesnocancel(
            "Unsaved changes",
            f"You have unsaved changes in {n} file{'s' if n != 1 else ''}.\n\n"
            f"Save before {action}?")
        if response is None:              # cancel, stay put
            return False
        if response:                      # yes, save first
            self._save_all()
            if self._unsaved:             # one or more files failed to save
                return messagebox.askyesno("Save incomplete", incomplete_prompt)
        return True                       # no, discard

    def _set_target(self, path: pathlib.Path) -> bool:
        """Load a file/directory in the background. Returns False if it was
        refused (task already running, or the user cancelled the unsaved prompt)."""
        if self._busy:
            self._log("WARN", "Still working on the previous task — try again in a moment.")
            return False
        if not self._resolve_unsaved(
                "loading a new path",
                "Some files could not be saved. Load the new path anyway and "
                "lose those changes?"):
            return False

        self._path_var.set(str(path))
        self._save_config("last_path", str(path))
        self._target_path = path
        self._json_files  = []
        self._loaded_data = {}
        self._loaded_fmt  = {}
        self._loaded_enc  = {}
        self._index       = {}
        self._index_epoch += 1
        self._unsaved     = set()
        self._refresh_save_button()

        self._file_count_label.configure(text="Scanning…", text_color=TEXT_DIM)
        self._results_summary_label.configure(
            text="Search results open in a separate window.")
        if self._results_win is not None and self._results_win.winfo_exists():
            self._results_win.show_empty(
                "Load a file or directory, then search for a model path or EditorID.")
            self._results_win.refresh_files()

        def work(progress):
            files = collect_json_files(path)
            total = len(files)
            loaded, errors = {}, []
            for i, f in enumerate(files, 1):
                try:
                    data, fmt, enc = load_json(f)
                    if data is not None:
                        loaded[f] = (data, fmt, enc, build_search_index(data), _undo_text(data))
                except Exception as e:  # noqa: BLE001 - reported per file
                    errors.append((f, e))
                if i % 25 == 0 or i == total:
                    progress(f"Loading files… {i}/{total}")
            return files, loaded, errors

        return self._run_task("Scanning…", work,
                              lambda result: self._finish_target(path, result))

    def _finish_target(self, path: pathlib.Path, result):
        files, loaded, errors = result
        self._json_files = files
        self._undo, self._redo, self._undo_group = [], [], None
        self._snap, self._saved_text = {}, {}
        for f, (data, fmt, enc, idx, text) in loaded.items():
            self._loaded_data[f] = data
            self._loaded_fmt[f]  = fmt
            self._loaded_enc[f]  = enc
            self._index[f]       = idx
            self._snap[f] = self._saved_text[f] = text
        self._refresh_undo_buttons()
        for f, err in errors:
            self._log("ERROR", f'Could not parse "{f.name}": {err}')

        n = len(files)
        if n == 0:
            self._file_count_label.configure(text="No JSON files found.", text_color=TEXT_ERR)
            self._log("WARN", f'No JSON files found at "{path}".')
        else:
            label = "1 JSON file ready." if n == 1 else f"{n} JSON files ready."
            if errors:
                label += f" ({len(errors)} failed to parse)"
            self._file_count_label.configure(
                text=label, text_color=TEXT_WARN if errors else TEXT_OK)
            self._log("INFO", f'Loaded target: "{path}"  ({n} JSON file{"s" if n != 1 else ""})')
        if self._results_win is not None and self._results_win.winfo_exists():
            self._results_win.refresh_files()   # the browse list shows what was just loaded
        if not self._viewer.running():     # warm start: the viewer reads the load order now, hidden
            self._viewer.start(hidden=True)                    # (start() sends the loaded files)
        else:
            self._viewer.send_dataset()    # the 3D viewer sees what was just loaded
        if self._viewer.running() and self._viewer.opened:   # ... and shows its first entry
            pick = self._first_entry_to_show()
            if pick is not None:
                self._view_in_3d(*pick)

    def _ensure_loaded(self) -> bool:
        """True if there is loaded data to work on. If not, explains why (or
        starts loading a typed-but-not-yet-loaded path)."""
        if self._busy:
            self._log("WARN", "Still loading — try again in a moment.")
            return False
        if self._loaded_data:
            return True
        raw = self._path_var.get().strip()
        if raw and (self._target_path is None or str(self._target_path) != raw):
            self._load_from_typed_path()
            self._log("INFO", "Loading that path now — run the action again once it finishes.")
        else:
            self._log("WARN", "Select or load a file / directory first.")
        return False

    # -- Search -------------------------------------------------------------

    def _on_search_mode_change(self, _value=None):
        if self._search_mode_var.get() == "Light Type":
            self._search_entry.configure(
                placeholder_text="Light type  (case-insensitive)  e.g.  DefaultTorch01_Fast")
            # this filter would just duplicate the primary search in this mode.
            self._filter_lt_col.pack_forget()
        else:
            self._search_entry.configure(
                placeholder_text="Model path or EditorID  (case-insensitive)  e.g.  clutter\\common\\torchpermanent01.nif")
            self._filter_lt_col.pack(side="left", fill="x", expand=True, padx=(0, 8),
                                     before=self._filter_shadow_col)

    def _do_search(self):
        if not self._ensure_loaded():
            return

        search_by = "light" if self._search_mode_var.get() == "Light Type" else "id"

        query = self._search_var.get().strip()
        if not query:
            msg = ("Enter a light type to search." if search_by == "light"
                   else "Enter a model path or EditorID to search.")
            self._log("WARN", msg)
            return

        # read every Tk variable here; the worker thread must not touch Tk
        fw = self._filter_wl_var.get() if self._filter_wl_on.get() else ""
        fb = self._filter_bl_var.get() if self._filter_bl_on.get() else ""
        fl = self._filter_lt_var.get() if (search_by == "id" and self._filter_lt_on.get()) else ""
        shadow_only = self._filter_shadow_on.get()

        active_filters = []
        if fw:
            active_filters.append(f"whitelist='{fw.strip()}'")
        if fb:
            active_filters.append(f"blacklist='{fb.strip()}'")
        if fl:
            active_filters.append(f"light='{fl.strip()}'")
        if shadow_only:
            active_filters.append("shadow flag only")
        filter_str = f"  [{', '.join(active_filters)}]" if active_filters else ""

        files = list(self._json_files)
        epoch = self._index_epoch

        def work(progress):
            all_matches: list[tuple[pathlib.Path, dict]] = []
            rebuilt: dict[pathlib.Path, list] = {}
            for jfile in files:
                data = self._loaded_data.get(jfile)
                if data is None:
                    continue            # failed to parse / empty file
                idx = self._index.get(jfile)
                if idx is None:         # dropped after an edit; rebuild lazily
                    idx = rebuilt[jfile] = build_search_index(data)
                for m in search_entries(data, query,
                                        filter_whitelist=fw,
                                        filter_blacklist=fb,
                                        filter_light=fl,
                                        filter_shadow_only=shadow_only,
                                        search_by=search_by,
                                        index=idx):
                    all_matches.append((jfile, m))
            return all_matches, rebuilt

        def done(result):
            all_matches, rebuilt = result
            if epoch == self._index_epoch:   # nothing was edited mid-search
                self._index.update(rebuilt)
            self._finish_search(query, filter_str, all_matches)

        self._run_task("Searching…", work, done)

    def _finish_search(self, query: str, filter_str: str, all_matches: list):
        if not all_matches:
            self._log("INFO", f'No matches found for "{query}".')
            msg = f'No entries matched "{query}".\nCheck spelling or try a different ID.'
            self._results_summary_label.configure(text="No matches found for last search.")
            self._get_results_window().show_empty(msg)
            return

        n = len(all_matches)
        self._log("OK", f'{n} match{"es" if n != 1 else ""} found for "{query}"{filter_str}. '
                        "Blank fields are left unchanged when you apply.")

        summary = f'{n} match{"es" if n != 1 else ""} for "{query}"{filter_str}'
        self._results_summary_label.configure(text=summary)
        self._get_results_window().show_matches(all_matches, summary)

    # -- Results window ----------------------------------------------------

    def _get_results_window(self) -> ResultsWindow:
        if self._results_win is None or not self._results_win.winfo_exists():
            self._results_win = ResultsWindow(
                self,
                on_mark_unsaved=self._mark_unsaved,
                on_log=self._log,
                get_target_path=lambda: self._target_path,
                on_view_3d=self._view_in_3d,
                get_files=lambda: [f for f in self._json_files if f in self._loaded_data],
                browse=self._browse_matches,
                get_data=lambda f: self._loaded_data.get(f),
                on_structure=self._on_structure,
                rerun_search=self._do_search,
                on_undo=self._do_undo, on_redo=self._do_redo)
        return self._results_win

    def _browse_matches(self, files) -> list | None:
        """Every light of the given files, as result rows (the browse list); None while a
        background task is changing the loaded data."""
        if self._busy:
            self._log("WARN", "Still working on the previous task — click the file again in a moment.")
            return None
        out = []
        for f in files:
            data = self._loaded_data.get(f)
            if data is None:
                continue
            idx = self._index.get(f)
            if idx is None:               # dropped after an edit; rebuilt here
                idx = self._index[f] = build_search_index(data)
            out.extend((f, m) for m in browse_entries(idx))
        return out

    def _browse_files(self):
        if not self._ensure_loaded():
            return
        win = self._get_results_window()
        win.refresh_files()
        win._present()
        win.select_file_node("all")

    def _show_results_window(self):
        self._get_results_window()._present()

    def _apply_bulk_rules(self, numeric_rules: dict | None, string_values: dict | None):
        if numeric_rules is None:
            self._log("WARN", "No rules were set — nothing to apply.")
            return
        if self._busy:
            self._log("WARN", "Still working on the previous task — try again in a moment.")
            return
        if self._results_win is None or not self._results_win.winfo_exists() \
                or not self._results_win.has_matches():
            self._log("WARN", "Run a search first — there are no results to apply rules to.")
            return
        self._results_win.apply_rules(numeric_rules, string_values)
        self._show_results_window()

    # -- FormID / model add-edit-delete ------------------------------------

    def _on_id_edit_mode_change(self, _value=None):
        kind    = self._id_key_var.get()
        action  = self._id_action_var.get()
        noun    = {"FormID": "FormID", "Model": "model path", "Node": "node"}[kind]
        ex_find = {"FormID": "CandleHornTable01",
                   "Model":  "clutter\\common\\torchpermanent01.nif",
                   "Node":   "ImpChandellierCandle01:11"}[kind]
        ex_new  = {"FormID": "NewCandle01",
                   "Model":  "clutter\\common\\newmesh.nif",
                   "Node":   "NewNodeName01"}[kind]

        self._id_find_lbl.configure(text=f"Find {noun}")
        self._id_find_entry.configure(
            placeholder_text=f"e.g. {ex_find}")

        if action == "Delete":
            self._id_new_lbl.configure(text="(not used)")
            self._id_new_entry.configure(
                state="disabled", fg_color=BG_DEEP, border_color=BG_DEEP,
                text_color=TEXT_DIM, placeholder_text="")
        else:
            self._id_new_lbl.configure(
                text="Add" if action == "Add" else "Replace with")
            self._id_new_entry.configure(
                state="normal", fg_color=BG_SURFACE, border_color=BORDER,
                text_color=TEXT_MAIN, placeholder_text=f"e.g. {ex_new}")

    def _do_id_edit(self):
        if not self._ensure_loaded():
            return

        kind   = self._id_key_var.get()
        key    = {"FormID": "formIDs", "Model": "models", "Node": "nodes"}[kind]
        unit   = "light" if key == "nodes" else "block"
        action = self._id_action_var.get().lower()
        target = self._id_find_var.get().strip()
        new    = self._id_new_var.get().strip()

        if not target:
            self._log("WARN", f"Enter the existing {kind} to find.")
            return
        if action != "delete" and not new:
            self._log("WARN", f"Enter the new {kind} value.")
            return
        if action == "delete":
            note = ("Lights keep their other settings if their node list becomes empty."
                    if key == "nodes" else
                    "Blocks left with no formIDs or models will be removed entirely.")
            if not messagebox.askyesno(
                    "Confirm delete",
                    f'Remove "{target}" from every {key} list in all loaded files?\n\n'
                    f"{note} Nothing is written to disk until you click Save All Files."):
                return

        files = [f for f in self._json_files
                 if isinstance(self._loaded_data.get(f), list)]

        def work(progress):
            totals = {"matched": 0, "changed": 0, "skipped": 0,
                      "dropped": 0, "orphaned": 0}
            changed_files, errors = [], []
            for jfile in files:
                try:
                    r = modify_id_entries(self._loaded_data[jfile], key, target, action, new)
                except Exception as e:  # noqa: BLE001 - reported per file
                    errors.append((jfile, e))
                    continue
                for k in totals:
                    totals[k] += r[k]
                if r["changed"]:
                    changed_files.append(jfile)
            return totals, changed_files, errors

        def done(result):
            self._finish_id_edit(key, unit, action, target, new, result)

        self._run_task("Editing…", work, done)

    def _finish_id_edit(self, key, unit, action, target, new, result):
        totals, changed_files, errors = result
        # mark on the Tk thread; this also drops those files' search indexes
        for jfile in changed_files:
            self._mark_unsaved(jfile)
        for jfile, err in errors:
            self._log("ERROR", f'Could not edit "{jfile.name}": {err}')

        if totals["matched"] == 0:
            self._log("INFO", f'No {key} entries matched "{target}".')
            return

        # removed blocks shift the entry numbers after them: the viewer's entry may now
        # be another one, so it lets go of it
        if (totals["dropped"] and self._viewer_last is not None
                and any(str(f) == self._viewer_last[0] for f in changed_files)):
            self._viewer.send({"cmd": "clear"})
            self._viewer_last = None

        files_changed = len(changed_files)
        past = {"add": "Added", "edit": "Edited", "delete": "Deleted"}[action]
        n = totals["changed"]
        msg = (f'{past} {key} entry in {n} {unit}{"s" if n != 1 else ""} across '
               f'{files_changed} file{"s" if files_changed != 1 else ""} for "{target}"')
        if action != "delete":
            msg += f' -> "{new}"'
        if totals["skipped"]:
            msg += f'  ({totals["skipped"]} skipped: already present)'
        if totals["dropped"]:
            msg += f'  ({totals["dropped"]} empty block(s) removed)'
        self._log("OK", msg + ". Click Save All Files to write changes.")
        if totals["orphaned"]:
            self._log("WARN", f'{totals["orphaned"]} light(s) now have no nodes and no '
                              "points, so they will not be placed anywhere.")

        # existing result cards would now be stale, so close the results window
        if self._results_win is not None and self._results_win.winfo_exists():
            self._results_win.destroy()
        self._results_win = None
        self._results_summary_label.configure(
            text="Search results open in a separate window.")

    # -- Save ---------------------------------------------------------------

    def _mark_unsaved(self, path: pathlib.Path):
        self._record_undo(path)
        self._unsaved.add(path)
        # light data may have changed, so this file's cached search index is stale
        self._index.pop(path, None)
        self._index_epoch += 1
        self._refresh_save_button()
        self._viewer.file_changed(path)    # the 3D viewer follows edits before they are saved

    def _record_undo(self, path: pathlib.Path):
        """Every change of one Tk turn (one apply, one bulk rule, one drag) is one undo step."""
        data = self._loaded_data.get(path)
        if data is None:
            return
        now = _undo_text(data)
        before = self._snap.get(path)
        if before is None:                  # not recorded at load: from here on it is
            self._snap[path] = now
            return
        if before == now:
            return
        if self._undo_group is None:
            self._undo_group = {}
            self.after_idle(self._close_undo_group)
        self._undo_group.setdefault(path, before)
        self._snap[path] = now
        self._redo.clear()

    def _close_undo_group(self):
        if self._undo_group:
            self._undo.append(self._undo_group)
            del self._undo[:-200]                      # the last 200 steps
        self._undo_group = None
        self._refresh_undo_buttons()

    def _do_undo(self):
        self._close_undo_group()
        if self._busy:
            self._log("WARN", "Still working on the previous task — undo in a moment.")
            return
        if not self._undo:
            self._log("INFO", "Nothing to undo.")
            return
        step = self._undo.pop()
        self._redo.append(self._restore_step(step))
        self._log("OK", f"Undone: {self._step_text(step)}")
        self._refresh_undo_buttons()

    def _do_redo(self):
        self._close_undo_group()
        if self._busy:
            self._log("WARN", "Still working on the previous task — redo in a moment.")
            return
        if not self._redo:
            self._log("INFO", "Nothing to redo.")
            return
        step = self._redo.pop()
        self._undo.append(self._restore_step(step))
        self._log("OK", f"Redone: {self._step_text(step)}")
        self._refresh_undo_buttons()

    @staticmethod
    def _step_text(step: dict) -> str:
        names = sorted(p.name for p in step)
        return ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")

    def _restore_step(self, step: dict) -> dict:
        """Put each file of a step back to its text; returns the opposite step."""
        back = {}
        for path, text in step.items():
            data = self._loaded_data.get(path)
            if data is None:
                continue
            back[path] = self._snap.get(path)
            restored = json.loads(text)
            data[:] = restored if isinstance(restored, list) else data
            self._snap[path] = text
            self._index.pop(path, None)
            self._index_epoch += 1
            if text == self._saved_text.get(path):
                self._unsaved.discard(path)
            else:
                self._unsaved.add(path)
            self._viewer.file_changed(path)
        self._refresh_save_button()
        if self._results_win is not None and self._results_win.winfo_exists():
            self._results_win.refresh_view()
        return back

    def _refresh_undo_buttons(self):
        for btn, stack in ((self._undo_btn, self._undo), (self._redo_btn, self._redo)):
            try:
                on = bool(stack)
                btn.configure(state="normal" if on else "disabled",
                              text_color=TEXT_MAIN if on else TEXT_DIM)
            except tk.TclError:
                pass

    def _on_structure(self, path: pathlib.Path):
        """Lights or entries of a file were added or removed: their numbers moved, so the viewer lets
        go of that file's entry and the rows are read again."""
        if self._viewer_last is not None and self._viewer_last[0] == str(path):
            self._viewer.send({"cmd": "clear"})
            self._viewer_last = None
        if self._results_win is not None and self._results_win.winfo_exists():
            self._results_win.refresh_view()

    def _apply_move(self, msg: dict):
        """A light dragged in the 3D view: its point (or its offset) written into the file, undoable."""
        path = next((f for f in self._json_files if str(f) == msg.get("path")), None)
        data = self._loaded_data.get(path) if path is not None else None
        try:
            entry = data[int(msg["entry"])]
            le = entry["lights"][int(msg["light"])]
            value = [_num_out(x) for x in msg["value"]]
        except (TypeError, KeyError, IndexError, ValueError):
            self._log("WARN", "3D viewer: the light that was moved is no longer in the file.")
            return
        if msg.get("kind") == "point":
            pts = le.get("points")
            slot = int(msg.get("slot", 0))
            if not isinstance(pts, list) or not (0 <= slot < len(pts)):
                return
            pts[slot] = value
            what = f"point {slot}"
        else:
            d = le.setdefault("data", {})
            d["offset"] = value
            what = "offset"
        self._mark_unsaved(path)
        self._log("OK", f'Moved light {msg["light"]} of entry {msg["entry"]} in "{path.name}": {what} = '
                        f'{format_vec(value)}. Ctrl+Z undoes it.')
        win = self._results_win
        if win is not None and win.winfo_exists():
            win.refresh_view()
            win.select_match(str(path), int(msg["entry"]), int(msg["light"]))

    def _refresh_save_button(self):
        # coalesced: a bulk apply can mark hundreds of files in one go
        if self._save_refresh_pending:
            return
        self._save_refresh_pending = True
        self.after_idle(self._do_refresh_save_button)

    def _do_refresh_save_button(self):
        self._save_refresh_pending = False
        try:
            n = len(self._unsaved)
            if n:
                self._save_all_btn.configure(
                    state="normal", text=f"Save All Files ({n})",
                    fg_color="#d4b800", hover_color="#a89100",
                    text_color="#0f0f14")
            else:
                self._save_all_btn.configure(
                    state="disabled", text="Save All Files",
                    fg_color=BG_SURFACE, hover_color=BG_SURFACE,
                    text_color=TEXT_DIM)
        except tk.TclError:
            pass    # window already destroyed

    def _save_all(self):
        if not self._unsaved:
            return
        failed = []
        for path in sorted(self._unsaved):
            try:
                save_json(path, self._loaded_data[path],
                          fmt=self._loaded_fmt.get(path),
                          encoding=self._loaded_enc.get(path))
                self._unsaved.discard(path)     # only files that really saved
                self._saved_text[path] = self._snap.get(path) or _undo_text(self._loaded_data[path])
                self._log("OK", f'Saved "{path.name}"')
            except Exception as e:
                failed.append(path.name)
                self._log("ERROR", f'Failed to save "{path.name}": {e}')

        # files that failed stay in self._unsaved, so the button stays lit and
        # the exit / load prompts still protect them
        self._refresh_save_button()

        if failed:
            messagebox.showerror("Save errors", "Failed to save:\n" + "\n".join(failed))

    # -- Exit handling ------------------------------------------------------

    def _on_close(self):
        if not self._resolve_unsaved(
                "exiting", "Some files could not be saved. Exit anyway?"):
            return
        self._viewer.stop()
        self.destroy()


# -- Entry point ----------------------------------------------------------------

def _autotest(app, spec):
    """LIGHTEDITOR_AUTOTEST="<json file>|<entry>|<picture>|<report>": load the file, show
    the entry in the 3D viewer, then save the viewer's picture and every viewer message -
    the whole editor-to-viewer path of the packed program, run with no clicks."""
    jpath, entry, shot, report = spec.split("|")
    events = []
    real = app._on_viewer_event

    def spy(msg):
        events.append(msg)
        real(msg)
    app._viewer.on_event = spy
    app._set_target(pathlib.Path(jpath))

    def step(n=0):
        if app._busy or not app._loaded_data:
            app.after(200, step, n)
            return
        if n == 0:
            if entry == "open":                 # the main window's Open 3D Viewer button
                app._open_viewer()
            else:
                app._view_in_3d(pathlib.Path(jpath), int(entry), 0)
        if n < 150 and not any("placed" in str(e.get("text", "")) for e in events):
            app.after(400, step, n + 1)
            return
        app._viewer.send({"cmd": "shot", "path": shot})
        app.after(5000, finish)

    def finish():
        pathlib.Path(report).write_text(json.dumps({"events": events, "running": app._viewer.running(),
                                                    "command": app._viewer.last_command},
                                                   indent=1, default=str), encoding="utf-8")
        app._viewer.stop()
        app.destroy()
    app.after(500, step)


if __name__ == "__main__":
    app = LightPlacerApp()
    if os.environ.get("LIGHTEDITOR_AUTOTEST"):
        _autotest(app, os.environ["LIGHTEDITOR_AUTOTEST"])
    app.mainloop()
