"""The three panels fold to their header and open again on a click on that header (a hidden window, real button
handlers): pictures open, folded, open again. Args: <tool folder> <picture folder>. Reads the testing MO2's Lumina."""
import os
import sys
import time

TOOL, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, TOOL)
from lightview import app as A, hud  # noqa: E402

os.makedirs(OUT, exist_ok=True)
v = A.Viewer(visible=False)
v.settings = {"mo2_ini": r"C:\Modding\Claude Testing\Testing MO2\ModOrganizer.ini", "mo2_profile": "Lumina"}
import json  # noqa: E402
lp = r"C:\Modding\Claude Testing\Testing MO2\mods\Lumina - Patches\LightPlacer\Whiterun\WhiterunArcadiasCauldron.json"
v.world.dataset.set_all({lp: json.load(open(lp, encoding="utf-8-sig"))})
v.show(lp, 0, None)


def settle(sec=60):
    end = time.time() + sec
    while time.time() < end:
        v.glfw.poll_events()
        v._drain()
        if v.view is not None and not v.tex_pending and getattr(v, "_source_state", "") == "ready" and v.cmd_q.empty():
            v.draw()
            v.dirty = False
            return True
        time.sleep(0.03)
    return False


assert settle(600), "view did not load"
v.select(0)
v._mark()
v.draw()
g = v.glfw
ok = True
print("headers:", sorted(hud.HEADERS))
if sorted(hud.HEADERS) != ["info", "keys", "light"]:
    ok = False
v.screenshot(os.path.join(OUT, "fold 1 open.png"), (1280, 800))
s = v._menu_scale()


def click_header(key):
    x0, y0, x1, y1 = hud.HEADERS[key]
    cx, cy = (x0 + 40) / s, ((y0 + y1) / 2) / s
    v._on_move(v.win, cx, cy)
    v._on_button(v.win, g.MOUSE_BUTTON_LEFT, g.PRESS, 0)
    v._on_button(v.win, g.MOUSE_BUTTON_LEFT, g.RELEASE, 0)
    v.draw()


for key in ("info", "light", "keys"):
    click_header(key)
    if not v.collapsed.get(key):
        ok = False
        print("NOT FOLDED:", key)
v.screenshot(os.path.join(OUT, "fold 2 folded.png"), (1280, 800))
for key in ("info", "light", "keys"):
    click_header(key)
    if v.collapsed.get(key):
        ok = False
        print("NOT OPENED:", key)
v.screenshot(os.path.join(OUT, "fold 3 open again.png"), (1280, 800))
print("selected light kept:", v.selected == 0)
print("FOLD TEST", "PASS" if ok and v.selected == 0 else "FAIL")
v.glfw.terminate()
