"""
Plugin (ESM / ESP / ESL) reader: just the records a Light Placer preview needs.

- LIGH: editor ID, DATA (radius, color, flags, falloff exponent, FOV, near clip),
  FNAM fade, model. Layout = CommonLibSSE OBJ_LIGH (DATA 0x28 bytes, then value
  and weight).
- every object with a model: editor ID + MODL (ARMO: its world model MOD2 and its
  armatures; ARMA: MOD2; RFCT: its art object; FLOR / TREE: whether it has a
  produce item, which makes Light Placer points follow the harvest switch).
- LGTM (lighting templates) and IMGS (imagespaces), for an interior's own lighting
  (celllight.py).

Only the wanted top-level groups are read; every other group is skipped by its
size. Results are cached on disk per plugin (keyed by size + time). The load
order is merged the way the engine does: the last plugin to define a record
wins it, and an editor ID points at the last record loaded with it.
"""
from __future__ import annotations

import os
import pickle
import struct
import threading
import zlib

from .vfs import cache_dir

LIGHT_SIG = b"LIGH"
MODEL_SIGS = {b"STAT", b"MSTT", b"MISC", b"ACTI", b"FURN", b"CONT", b"DOOR", b"FLOR", b"TREE",
              b"WEAP", b"AMMO", b"BOOK", b"INGR", b"ALCH", b"SCRL", b"SLGM", b"KEYM", b"IDLM",
              b"TACT", b"ARTO", b"PROJ", b"EXPL", b"HAZD", b"ADDN", b"MOVS", b"BPTD", b"GRAS",
              b"ARMO", b"ARMA", b"RFCT", b"LIGH", b"SPGD", b"TXST", b"LVLI", b"SCOL", b"APPA"}
WANTED = MODEL_SIGS | {LIGHT_SIG, b"LTEX", b"LGTM", b"IMGS"}

FLAG_ESM = 0x1
FLAG_COMPRESSED = 0x40000
FLAG_ESL = 0x200

# TES_LIGHT_FLAGS (CommonLibSSE) + Community Shaders' extensions
LF_DYNAMIC = 1 << 0
LF_NEGATIVE = 1 << 2
LF_FLICKER = 1 << 3
LF_OFF_BY_DEFAULT = 1 << 5
LF_FLICKER_SLOW = 1 << 6
LF_PULSE = 1 << 7
LF_PULSE_SLOW = 1 << 8
LF_SPOTLIGHT = 1 << 9
LF_SPOT_SHADOW = 1 << 10
LF_HEMI_SHADOW = 1 << 11
LF_OMNI_SHADOW = 1 << 12
LF_PORTAL_STRICT = 1 << 13
LF_INVERSE_SQUARE = 1 << 14
LF_LINEAR = 1 << 15

LIGHT_FLAG_NAMES = [
    (LF_DYNAMIC, "Dynamic"), (LF_NEGATIVE, "Negative"), (LF_FLICKER, "Flicker"),
    (LF_OFF_BY_DEFAULT, "Off by default"), (LF_FLICKER_SLOW, "Flicker slow"), (LF_PULSE, "Pulse"),
    (LF_PULSE_SLOW, "Pulse slow"), (LF_SPOTLIGHT, "Spotlight"), (LF_SPOT_SHADOW, "Spot shadow"),
    (LF_HEMI_SHADOW, "Hemi shadow"), (LF_OMNI_SHADOW, "Omni shadow"),
    (LF_PORTAL_STRICT, "Portal strict"), (LF_INVERSE_SQUARE, "Inverse square (CS)"),
    (LF_LINEAR, "Linear (CS)"),
]

CACHE_VERSION = 7                # 7: the plugin's description (Luma Utility reads only "[Luma]" plugins' folders)


def _zstr(b: bytes) -> str:
    return b.split(b"\x00", 1)[0].decode("cp1252", "replace")


def _subrecords(data: bytes):
    pos = 0
    n = len(data)
    big = None
    while pos + 6 <= n:
        sig = data[pos:pos + 4]
        size = struct.unpack_from("<H", data, pos + 4)[0]
        pos += 6
        if big is not None:
            size = big
            big = None
        if sig == b"XXXX":
            big = struct.unpack_from("<I", data, pos)[0]
            pos += size
            continue
        yield sig, data[pos:pos + size]
        pos += size


def _parse_record(sig: bytes, data: bytes):
    edid = ""
    out = {}
    armas = []
    for s, d in _subrecords(data):
        if s == b"EDID":
            edid = _zstr(d)
        elif s == b"MODL":
            if sig == b"ARMO":
                if len(d) >= 4:
                    armas.append(struct.unpack_from("<I", d)[0])
            else:
                out["model"] = _zstr(d)
        elif s == b"MOD2" and sig in (b"ARMO", b"ARMA"):
            out.setdefault("model", _zstr(d))
        elif s == b"MOD3" and sig == b"ARMA":
            out.setdefault("model_f", _zstr(d))
        elif s == b"DATA" and sig == b"LIGH" and len(d) >= 0x28:
            (time, radius, r, g, b, _a, flags, falloff, fov, near, period, iamp, mamp) = \
                struct.unpack_from("<iIBBBBIffffff", d)
            out["light"] = {"time": time, "radius": radius, "color": (r, g, b), "flags": flags,
                            "falloff": falloff, "fov": fov, "near": near,
                            "flicker_period": period, "flicker_intensity": iamp,
                            "flicker_movement": mamp}
        elif s == b"FNAM" and sig == b"LIGH" and len(d) >= 4:
            out["fade"] = struct.unpack_from("<f", d)[0]
        elif s == b"DATA" and sig == b"RFCT" and len(d) >= 4:
            out["art"] = struct.unpack_from("<I", d)[0]
        elif s == b"TNAM" and sig == b"LTEX" and len(d) >= 4:
            out["txst"] = struct.unpack_from("<I", d)[0]
        elif s == b"TX00" and sig == b"TXST":
            out["diffuse"] = _zstr(d)
        elif s == b"PFIG" and sig in (b"FLOR", b"TREE") and len(d) >= 4:
            out["produce"] = struct.unpack_from("<I", d)[0]
        # a lighting template: its DATA (the cell lighting layout, read by celllight.py) and its six
        # directional ambient colors (DALC)
        elif s == b"DATA" and sig == b"LGTM" and len(d) >= 40:
            out["lgtm"] = bytes(d)
        elif s == b"DALC" and sig == b"LGTM" and len(d) >= 24:
            out["dalc"] = bytes(d)
        # an imagespace: HDR (HNAM, 9 floats), cinematic (CNAM: saturation, brightness, contrast), tint
        # (TNAM: amount, red, green, blue)
        elif s == b"HNAM" and sig == b"IMGS" and len(d) >= 36:
            out["hdr"] = struct.unpack_from("<9f", d)
        elif s == b"CNAM" and sig == b"IMGS" and len(d) >= 12:
            out["cinematic"] = struct.unpack_from("<3f", d)
        elif s == b"TNAM" and sig == b"IMGS" and len(d) >= 16:
            out["tint"] = struct.unpack_from("<4f", d)
    if armas:
        out["armas"] = armas
    return edid, out


def read_plugin(path: str) -> dict:
    """{'masters': [...], 'flags': int, 'records': [(sig str, raw formid, edid, payload)]}"""
    recs = []
    with open(path, "rb") as f:
        head = f.read(24)
        if len(head) < 24 or head[:4] != b"TES4":
            raise ValueError("not a Skyrim plugin")
        size, flags = struct.unpack_from("<II", head, 4)
        hdata = f.read(size)
        masters = [_zstr(d) for s, d in _subrecords(hdata) if s == b"MAST"]
        description = next((_zstr(d) for s, d in _subrecords(hdata) if s == b"SNAM"), "")
        while True:
            gh = f.read(24)
            if len(gh) < 24:
                break
            if gh[:4] != b"GRUP":
                break
            gsize = struct.unpack_from("<I", gh, 4)[0]
            label = gh[8:12]
            if gsize < 24:            # a damaged group: nothing after it can be trusted
                break
            if label not in WANTED:
                f.seek(gsize - 24, 1)
                continue
            body = f.read(gsize - 24)
            pos = 0
            n = len(body)
            while pos + 24 <= n:
                sig = body[pos:pos + 4]
                rsize, rflags, fid = struct.unpack_from("<III", body, pos + 4)
                if sig == b"GRUP":
                    pos += rsize          # nested groups never hold the types we read
                    continue
                data = body[pos + 24:pos + 24 + rsize]
                pos += 24 + rsize
                if rflags & 0x20:         # deleted
                    recs.append((sig.decode("ascii", "replace"), fid, "", {"deleted": True}))
                    continue
                if rflags & FLAG_COMPRESSED:
                    try:
                        data = zlib.decompress(data[4:])
                    except zlib.error:
                        continue
                edid, payload = _parse_record(sig, data)
                recs.append((sig.decode("ascii", "replace"), fid, edid, payload))
    return {"masters": masters, "flags": flags, "records": recs, "description": description}


class _PluginCache:
    def __init__(self):
        self.path = os.path.join(cache_dir(), "plugin index v%d.pickle" % CACHE_VERSION)
        for name in os.listdir(cache_dir()):      # older formats are never read again
            if name.startswith("plugin index v") and name.endswith(".pickle"):
                try:
                    older = int(name[len("plugin index v"):-len(".pickle")]) < CACHE_VERSION
                except ValueError:
                    older = False
                if older:                              # a newer build's cache is left alone
                    try:
                        os.remove(os.path.join(cache_dir(), name))
                    except OSError:
                        pass
        self.lock = threading.Lock()
        self.data = None
        self.dirty = False

    def get(self, path: str) -> dict | None:
        try:
            st = os.stat(path)
        except OSError:
            return None
        sig = (st.st_size, st.st_mtime_ns)
        with self.lock:
            if self.data is None:
                try:
                    with open(self.path, "rb") as f:
                        self.data = pickle.load(f)
                except Exception:
                    self.data = {}
            hit = self.data.get(path)
            if hit and hit[0] == sig:
                return hit[1]
        try:
            parsed = read_plugin(path)
        except (OSError, ValueError, struct.error) as e:
            parsed = {"masters": [], "flags": 0, "records": [], "error": str(e)}
        with self.lock:
            self.data[path] = (sig, parsed)
            self.dirty = True
        return parsed

    def save(self):
        with self.lock:
            if not self.dirty or self.data is None:
                return
            tmp = self.path + ".tmp"
            try:
                with open(tmp, "wb") as f:
                    pickle.dump(self.data, f, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp, self.path)
                self.dirty = False
            except OSError:
                pass


_CACHE = _PluginCache()


class Records:
    """The merged load order: records by (origin plugin, local id), editor IDs."""

    def __init__(self, source, progress=None):
        self.source = source
        self.records: dict[tuple, dict] = {}
        self.edids: dict[str, tuple] = {}
        self.plugin_info: dict[str, dict] = {}
        self.regular: list[str] = []      # runtime index -> plugin (lower)
        self.light: list[str] = []        # FE light index -> plugin (lower)
        self.missing: list[str] = []
        self.errors: list[str] = []
        total = len(source.plugins)
        for i, name in enumerate(source.plugins):
            if progress and (i % 25 == 0 or i == total - 1):
                progress("Reading plugins %d/%d" % (i + 1, total))
            path = source.plugin_path(name)
            if not path:
                self.missing.append(name)
                continue
            parsed = _CACHE.get(path)
            if parsed is None:
                self.missing.append(name)
                continue
            if parsed.get("error"):
                self.errors.append("%s: %s" % (name, parsed["error"]))
            low = name.lower()
            is_light = bool(parsed["flags"] & FLAG_ESL) or low.endswith(".esl")
            (self.light if is_light else self.regular).append(low)
            self.plugin_info[low] = {"name": name, "masters": parsed["masters"], "light": is_light,
                                     "luma": "[Luma]" in (parsed.get("description") or "")}
            masters = [m.lower() for m in parsed["masters"]]
            for sig, fid, edid, payload in parsed["records"]:
                mi = fid >> 24
                origin = masters[mi] if mi < len(masters) else low
                key = (origin, fid & 0xFFFFFF)
                if payload.get("deleted"):
                    self.records.pop(key, None)
                    continue
                rec = {"sig": sig, "edid": edid, "plugin": name, "masters": masters, **payload}
                self.records[key] = rec
                if edid:
                    self.edids[edid.lower()] = key
        _CACHE.save()
        # Luma Utility's changes to lights, lighting templates and imagespaces, as the game has them after loading
        from . import luma
        self.luma = luma.apply_forms(self, source)

    # -- lookups ---------------------------------------------------------------

    def key_from_string(self, s: str):
        """Light Placer's RE::GetFormID: '0xABC~Plugin.esp', a bare hex runtime ID, or an
        editor ID."""
        s = s.strip()
        if "~" in s:
            a, b = s.split("~", 1)
            try:
                return (b.strip().lower(), int(a.strip(), 16) & 0xFFFFFF)
            except ValueError:
                return None
        # REX::STR::IS_ONLY_HEX(str, true): a runtime form ID only with its 0x prefix
        if s.lower().startswith("0x"):
            h = s[2:]
            if h and all(c in "0123456789abcdefABCDEF" for c in h):
                return self.key_from_runtime(int(h, 16))
        return self.edids.get(s.lower())

    def key_from_runtime(self, fid: int):
        hi = fid >> 24
        if hi == 0xFE:
            li = (fid >> 12) & 0xFFF
            if li < len(self.light):
                return (self.light[li], fid & 0xFFF)
            return None
        if hi < len(self.regular):
            return (self.regular[hi], fid & 0xFFFFFF)
        return None

    def get(self, key):
        return self.records.get(key) if key else None

    def resolve_link(self, rec: dict, raw_fid: int):
        """A form ID stored inside `rec` (its masters decide whose it is)."""
        masters = rec["masters"]
        mi = raw_fid >> 24
        origin = masters[mi] if mi < len(masters) else rec["plugin"].lower()
        return (origin, raw_fid & 0xFFFFFF)

    def find_light(self, light_field: str):
        """Light Placer's LIGH lookup: an editor ID, or 'A|B|C' = the first that exists."""
        for edid in [x.strip() for x in light_field.split("|")]:
            key = self.edids.get(edid.lower())
            rec = self.records.get(key) if key else None
            if rec and rec["sig"] == "LIGH" and "light" in rec:
                return edid, key, rec
        return None, None, None

    def model_for(self, key):
        """(model path relative to meshes\\, record, note) for a form."""
        rec = self.records.get(key)
        if rec is None:
            return None, None, "form not found in the load order"
        sig = rec["sig"]
        if sig == "ARMO":
            for raw in rec.get("armas", []):
                arma = self.records.get(self.resolve_link(rec, raw))
                if arma and arma.get("model"):
                    return arma["model"], rec, "armor: first armature's male 3rd-person model"
            if rec.get("model"):
                return rec["model"], rec, "armor: its ground model (no armature model found)"
            return None, rec, "armor has no model"
        if sig == "RFCT":
            art = self.records.get(self.resolve_link(rec, rec.get("art", 0))) if rec.get("art") else None
            if art and art.get("model"):
                return art["model"], rec, "visual effect: its art object's model"
            return None, rec, "visual effect has no art object model"
        if rec.get("model"):
            return rec["model"], rec, ""
        return None, rec, "%s record has no model" % sig

    def land_texture(self, key) -> str | None:
        """A landscape texture (LTEX) form's diffuse map, through its texture set."""
        rec = self.records.get(key)
        if not rec or rec["sig"] != "LTEX" or not rec.get("txst"):
            return None
        ts = self.records.get(self.resolve_link(rec, rec["txst"]))
        return (ts or {}).get("diffuse") or None

    def has_produce(self, key) -> bool:
        rec = self.records.get(key)
        return bool(rec and rec["sig"] in ("FLOR", "TREE") and rec.get("produce"))

    def describe(self, key) -> str:
        rec = self.records.get(key)
        if not rec:
            return "?"
        return "%s %s [%06X:%s]" % (rec["sig"], rec["edid"] or "(no editor ID)", key[1],
                                    self.plugin_info.get(key[0], {}).get("name", key[0]))
