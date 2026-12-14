"""Read-only: every interior of a load order, and every Luma file of it, checked against the viewer.

For each interior cell the expected lighting is worked out here on its own - straight from the plugins' cell
record and every Luma room file, applied the way LumaUtil's Config.h / Cell.h / Templates.h do it - and compared
with what the viewer's celllight.resolve gives (template, imagespace, the fields the inherit flags decide).
Every Luma Light / LightingTemplates / ImageSpaces file is compared with the record the viewer holds after it.
Args: <tool folder> <report.md> [--mo2-ini INI] [--profile P] [--with-mod <mod folder> --plugins "a.esp|b.esp"]
"""
import argparse
import collections
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("tool")
ap.add_argument("report")
ap.add_argument("--mo2-ini", default=r"C:\Modding\Claude Testing\Testing MO2\ModOrganizer.ini")
ap.add_argument("--profile", default="Lumina")
ap.add_argument("--with-mod", default="")
ap.add_argument("--plugins", default="")
a = ap.parse_args()
sys.path.insert(0, a.tool)
from lightview import celllight, esp, refs, scene, vfs  # noqa: E402

t0 = time.time()
src = vfs.from_mo2(a.mo2_ini, a.profile)
if a.with_mod:
    # the mod as the highest loose folder, its plugins at the end of the load order (nothing written anywhere)
    src = vfs.DataSource(label=src.label + " + " + os.path.basename(a.with_mod),
                         loose_roots=[(os.path.basename(a.with_mod), a.with_mod)] + list(src.loose_roots),
                         archive_names=list(src.archive_names),
                         plugins=list(src.plugins) + [p for p in a.plugins.split("|") if p], problems=[])
w = scene.World()
w.set_source(src)
rec = w.records
pl = w.placements()
idx = rec.luma
out = ["# Luma rooms audit - %s" % src.label, "", "Luma owners (\"[Luma]\" plugins, load order): %s" % ", ".join(idx.owners)]


def rgb(c):
    return tuple(int(c.get(k, 0)) for k in ("red", "green", "blue"))


def close(x, y):
    return abs(float(x) - float(y)) < 1e-3


def to255(t):
    return tuple(int(round(v * 255)) for v in t)


# ---- 1. forms Luma changes once: lights, templates, imagespaces
form_bad, form_n = [], collections.Counter()
for kind, sig in (("Light", "LIGH"), ("LightingTemplates", "LGTM"), ("ImageSpaces", "IMGS")):
    for owner in idx.owners:
        for plugin in idx.plugins_of(kind, owner):
            for local, path in idx._files(kind, owner, plugin).items():
                key = (plugin.lower(), local)
                r = rec.records.get(key)
                if r is None:
                    form_bad.append("%s: no %s %06X in %s (Luma finds no form there)" % (path, sig, local, plugin))
                    continue
                try:
                    js = json.loads(open(path, "rb").read().decode("utf-8-sig"))
                except ValueError:
                    form_n["unreadable " + kind] += 1
                    continue
                form_n[kind] += 1
                if any(path == s[0] for s in idx.skipped):
                    continue
                d = js.get("data") or {}
                if sig == "LIGH":
                    L = r.get("light") or {}
                    if "color" in d and tuple(L.get("color", ())) != rgb(d["color"]):
                        form_bad.append("%s: color %s, the file %s" % (path, L.get("color"), rgb(d["color"])))
                    if "radius" in d and L.get("radius") != d["radius"]:
                        form_bad.append("%s: radius %s, the file %s" % (path, L.get("radius"), d["radius"]))
                    if "fade" in js and not close(r.get("fade", -1), js["fade"]):
                        form_bad.append("%s: fade %s, the file %s" % (path, r.get("fade"), js["fade"]))
                    for flag, bit in (("InverseSquare", 14), ("OmniShadow", 12), ("Flicker", 3), ("Linear", 15)):
                        if flag in d.get("flags", {}) and bool(L.get("flags", 0) & (1 << bit)) != bool(d["flags"][flag]):
                            form_bad.append("%s: flag %s not as the file says" % (path, flag))
                elif sig == "IMGS":
                    cin = d.get("cinematic") or {}
                    got = r.get("cinematic") or (1, 1, 1)
                    for i, k in enumerate(("saturation", "brightness", "contrast")):
                        if k in cin and not close(got[i], cin[k]):
                            form_bad.append("%s: %s %s, the file %s" % (path, k, got[i], cin[k]))
                else:
                    f = celllight.template_fields(r)
                    if "fogNear" in d and not close(f["fog_near"], d["fogNear"]):
                        form_bad.append("%s: template fog near %s, the file %s" % (path, f["fog_near"], d["fogNear"]))
                    dal = ((js.get("directionalAmbientLightingColors") or {}).get("directional") or {}).get("z") or {}
                    if "min" in dal and to255(f["cube"][5]) != rgb(dal["min"]):
                        form_bad.append("%s: template Z- %s, the file %s" % (path, to255(f["cube"][5]), rgb(dal["min"])))
out += ["", "## Forms Luma changes once", "files read: %s" % dict(form_n), "differences: %d" % len(form_bad)]
out += ["- " + b for b in form_bad[:40]]

# ---- 2. every interior cell: expected from its record + its Luma files, worked out here, vs the viewer
cells = sorted(pl.cell_light)
diff, stats = [], collections.Counter()
for cell in cells:
    ck = pl.form_key(cell)
    xcll, ltmp, xcim = pl.cell_light[cell]
    files = idx.files_for("Cell", ck)
    exp_t = pl.form_key(ltmp) if ltmp >= 0 else None
    exp_i = pl.form_key(xcim) if xcim >= 0 else None
    exp_fields = {}            # Luma field -> value from the last file that has it
    inherit = {}
    used = 0
    for owner, path in files:
        try:
            js = json.loads(open(path, "rb").read().decode("utf-8-sig"))
        except ValueError:
            stats["room files that do not read (skipped in game)"] += 1
            continue
        used += 1
        L = js.get("lighting") or {}
        for k in ("fogNear", "fogFar", "fogPower", "fogMax", "directionalXY", "directionalZ", "directionalFade"):
            if k in L:
                exp_fields[k] = L[k]
        for k in ("ambient", "directional", "fogColorNear"):
            if k in L:
                exp_fields[k] = rgb(L[k])
        for k, v in (L.get("inherit") or {}).items():
            inherit[k] = v
        for k, sig in (("lightTemplate", "LGTM"), ("imagespace", "IMGS")):
            if k in js:
                v = js[k]
                key = None
                if isinstance(v, str) and ":" in v:
                    x, y = v.split(":", 1)
                    key = (y.lower(), int(x, 16))
                elif isinstance(v, str) and v != "null":
                    key = rec.edids.get(v.lower())
                r = rec.records.get(key) if key else None
                if r is not None and r.get("sig") == sig:
                    if k == "lightTemplate":
                        exp_t = key
                    else:
                        exp_i = key
                elif v != "null":
                    stats["room files linking a %s the load order lacks" % sig] += 1
    stats["interiors"] += 1
    stats["interiors with a Luma room file"] += 1 if used else 0
    got = celllight.resolve(pl, rec, cell)
    name = pl.cell_name.get(cell, "%06X:%s" % (ck[1], ck[0]))
    if got is None:
        if exp_t is not None:
            diff.append("%s: the viewer resolved nothing" % name)
        continue
    want_t = (rec.records.get(exp_t) or {}).get("edid", "") if exp_t else ""
    want_i = (rec.records.get(exp_i) or {}).get("edid", "") if exp_i else ""
    if want_t and got["template"] != want_t:
        diff.append("%s: template %s, expected %s" % (name, got["template"], want_t))
    if want_i and got["imagespace"] != want_i:
        diff.append("%s: imagespace %s, expected %s" % (name, got["imagespace"], want_i))
    tmpl = celllight.template_fields(rec.records[exp_t]) if exp_t and exp_t in rec.records and \
        rec.records[exp_t].get("sig") == "LGTM" else None
    for k, f, flag in (("fogNear", "fog_near", "FogNear"), ("fogFar", "fog_far", "FogFar"), ("fogPower", "fog_power", "FogPower"),
                       ("directionalZ", "rot_z", "DirectionalRotation")):
        if inherit.get(flag) and tmpl is not None:
            if not close(got[f], tmpl[f]):
                diff.append("%s: %s %s, its template's %s (inherited)" % (name, f, got[f], tmpl[f]))
        elif k in exp_fields and inherit.get(flag) is False and not close(got[f], exp_fields[k]):
            diff.append("%s: %s %s, the room file's %s" % (name, f, got[f], exp_fields[k]))
    if "ambient" in exp_fields and inherit.get("AmbientColor") is False and to255(got["ambient"]) != exp_fields["ambient"]:
        diff.append("%s: ambient %s, the room file's %s" % (name, to255(got["ambient"]), exp_fields["ambient"]))
    for n in got["notes"]:
        stats["note: " + n.split(":")[0]] += 1
    if got["template"] and not got["template"].upper().startswith("LUM") and used:
        stats["Luma-lit interiors whose template is not a LUM_ one"] += 1
out += ["", "## Interiors", "counts: %s" % json.dumps(dict(stats), indent=1), "differences: %d" % len(diff)]
out += ["- " + d for d in diff[:80]]

# ---- 3. room markers with their own lighting, and Luma's room bound files
rooms = pl.rooms
with_l = int((rooms["ltmp"] >= 0).sum()) if len(rooms) else 0
rb_files = sum(len(idx._files("ObjectReference", o, p)) for o in idx.owners for p in idx.plugins_of("ObjectReference", o))
rb_unmatched = []
room_keys = set(int(k) for k in rooms["key"]) if len(rooms) else set()
for o in idx.owners:
    for p in idx.plugins_of("ObjectReference", o):
        for local, path in idx._files("ObjectReference", o, p).items():
            gi = pl.form_int((p.lower(), local))
            if gi is None or gi not in room_keys:
                rb_unmatched.append(path)
out += ["", "## Room markers", "room markers placed: %d, with their own template: %d" % (len(rooms), with_l),
        "Luma room bound files: %d, naming no room marker of the load order: %d" % (rb_files, len(rb_unmatched))]
out += ["- " + p for p in rb_unmatched[:20]]
out += ["", "## Luma files the game skips (do not parse)"] + ["- %s: %s" % s for s in idx.skipped[:30]]
out += ["", "took %.0f s" % (time.time() - t0)]
os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
text = "\n".join(out) + "\n"
with open(a.report, "w", encoding="utf-8", newline="\n") as f:
    f.write(text)
print("forms differing:", len(form_bad), "| interiors differing:", len(diff), "| rooms:", len(rooms), "| report:", a.report)
sys.exit(1 if form_bad or diff else 0)
