"""Read-only: an interior's lighting as the viewer resolves it, checked against the Luma room file that lights it.
Args: <tool folder> [cell plugin] [cell local id hex]   (reads the testing MO2's Lumina profile)
Prints the resolved values beside the room file's and exits 1 on a difference."""
import json
import os
import sys

TOOL = sys.argv[1]
PLUGIN = (sys.argv[2] if len(sys.argv) > 2 else "Skyrim.esm").lower()
LOCAL = int(sys.argv[3], 16) if len(sys.argv) > 3 else 0x0165A3
sys.path.insert(0, TOOL)
from lightview import celllight, scene, vfs  # noqa: E402

src = vfs.from_mo2(r"C:\Modding\Claude Testing\Testing MO2\ModOrganizer.ini", "Lumina")
w = scene.World()
w.set_source(src)
pl = w.placements()
cell = pl.form_int((PLUGIN, LOCAL))
files = w.records.luma.files_for("Cell", (PLUGIN, LOCAL))
path = files[-1][1] if files else None
print("room files:", [f[1] for f in files])
data = json.loads(open(path, "rb").read().decode("utf-8-sig")) if path else None
got = celllight.resolve(pl, w.records, cell)
if got is None or data is None:
    print("FAIL: nothing resolved" if got is None else "FAIL: no room file found")
    sys.exit(1)
print("source:", got["source"], "| template:", got["template"], "| imagespace:", got["imagespace"], "| notes:", got["notes"])
bad = []
L = data.get("lighting") or {}
tk = w.records.luma.link(data.get("lightTemplate", "null"), "LGTM")
ik = w.records.luma.link(data.get("imagespace", "null"), "IMGS")
if tk and w.records.get(tk) and got["template"] != w.records.get(tk)["edid"]:
    bad.append("template %s, the file names %s" % (got["template"], w.records.get(tk)["edid"]))
if ik and w.records.get(ik) and got["imagespace"] != w.records.get(ik)["edid"]:
    bad.append("imagespace %s, the file names %s" % (got["imagespace"], w.records.get(ik)["edid"]))
inh = L.get("inherit") or {}
for js, key, flag in (("fogNear", "fog_near", "FogNear"), ("fogFar", "fog_far", "FogFar"), ("fogPower", "fog_power", "FogPower"),
                      ("directionalZ", "rot_z", "DirectionalRotation")):
    if js in L and not inh.get(flag) and abs(float(got[key]) - float(L[js])) > 1e-4:
        bad.append("%s %s, the file says %s" % (key, got[key], L[js]))
if "ambient" in L and not inh.get("AmbientColor"):
    want = tuple(L["ambient"][k] / 255.0 for k in ("red", "green", "blue"))
    if any(abs(a - b) > 1e-4 for a, b in zip(got["ambient"], want)):
        bad.append("ambient %s, the file says %s" % (got["ambient"], want))
    dal = ((L.get("directionalAmbientLightingColors") or {}).get("directional") or {}).get("z") or {}
    if dal:
        want_up = tuple(dal["max"][k] / 255.0 for k in ("red", "green", "blue"))
        if any(abs(a - b) > 1e-4 for a, b in zip(got["cube"][4], want_up)):
            bad.append("Z+ ambient %s, the file says %s" % (got["cube"][4], want_up))
print(json.dumps({k: got[k] for k in ("ambient", "directional", "fog_near", "fog_far", "fog_power", "fog_max", "rot_xy", "rot_z",
                                       "cinematic", "tint")}, default=str))
for b in bad:
    print("DIFFERS:", b)
print("PASS" if not bad else "FAIL")
sys.exit(1 if bad else 0)
