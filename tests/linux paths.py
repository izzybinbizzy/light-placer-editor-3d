"""Linux only: the viewer finds the load order under Proton and reads an MO2 run in Wine.

Builds a fake Steam library with a Proton prefix and a fake MO2 instance inside a Wine
prefix whose ModOrganizer.ini holds Windows paths, then checks both data routes read the
mod plugin named in Plugins.txt / the profile's plugins.txt.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lightview import vfs  # noqa: E402

PLUGIN_HEADER = b"TES4" + (0).to_bytes(4, "little") + b"\x00" * 16


def touch(path, data=PLUGIN_HEADER):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def main():
    fails = []
    root = tempfile.mkdtemp()
    lib = os.path.join(root, "steam", "steamapps")
    game = os.path.join(lib, "common", "Skyrim Special Edition")
    data = os.path.join(game, "Data")
    for m in vfs.BASE_MASTERS + ["ModA.esp"]:
        touch(os.path.join(data, m))
    pfx = os.path.join(lib, "compatdata", vfs.SKYRIM_SE_APPID, "pfx")
    local = os.path.join(pfx, "drive_c", "users", "steamuser", "AppData", "Local", "Skyrim Special Edition")
    write(os.path.join(local, "Plugins.txt"), "*ModA.esp\n")
    write(os.path.join(local, "loadorder.txt"), "ModA.esp\n")

    ds = vfs.from_data_folder(data)
    print("data folder plugins:", ds.plugins)
    if "ModA.esp" not in ds.plugins:
        fails.append("Data folder route: ModA.esp from the Proton prefix's Plugins.txt not read")

    wpfx = os.path.join(root, "wine")
    inst = os.path.join(wpfx, "drive_c", "MO2")
    touch(os.path.join(inst, "mods", "Mod B", "ModB.esp"))
    write(os.path.join(inst, "profiles", "Default", "modlist.txt"), "+Mod B\n")
    write(os.path.join(inst, "profiles", "Default", "plugins.txt"), "*ModB.esp\n")
    write(os.path.join(inst, "profiles", "Default", "loadorder.txt"), "ModB.esp\n")
    gwin = "Z:" + game.replace("/", "\\\\")
    write(os.path.join(inst, "ModOrganizer.ini"),
          "[General]\ngameName=Skyrim Special Edition\nselected_profile=@ByteArray(Default)\n"
          "gamePath=@ByteArray(%s)\n[Settings]\nbase_directory=C:\\\\MO2\n" % gwin)
    info = vfs.read_mo2_ini(os.path.join(inst, "ModOrganizer.ini"))
    print("mo2 paths:", info["base"], info["game"])
    if os.path.realpath(info["game"]) != os.path.realpath(game):
        fails.append("MO2 gamePath Z:\\... not mapped to %s (got %s)" % (game, info["game"]))
    if os.path.realpath(info["mods"]) != os.path.realpath(os.path.join(inst, "mods")):
        fails.append("MO2 C:\\MO2 base not mapped into the Wine prefix (got %s)" % info["mods"])
    ds2 = vfs.from_mo2(os.path.join(inst, "ModOrganizer.ini"))
    print("mo2 plugins:", ds2.plugins)
    if "ModB.esp" not in ds2.plugins or "Skyrim.esm" not in ds2.plugins:
        fails.append("MO2 route: plugins not read (%s)" % ds2.plugins)

    for f in fails:
        print("FAIL:", f)
    print("PASS" if not fails else "FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
