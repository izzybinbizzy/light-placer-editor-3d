"""The packed Linux program on a machine with no Skyrim: the editor window opens, and its 3D viewer
starts over the pipes, draws its window and overlay text, and writes a picture. Run under xvfb.
    python "tests/linux smoke.py" <program> <picture folder>
"""
import json
import os
import queue
import subprocess
import sys
import threading
import time

EXE, OUT = sys.argv[1], sys.argv[2]
NOWIN = 0x08000000 if os.name == "nt" else 0
os.makedirs(OUT, exist_ok=True)
fails = []

# the editor itself: it must stay up (a crash at start exits at once)
ed = subprocess.Popen([EXE], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=0x08000000 if os.name == "nt" else 0)
time.sleep(15)
if ed.poll() is not None:
    fails.append("the editor exited at start: %s" % ed.stderr.read().decode("utf-8", "replace")[-800:])
else:
    ed.terminate()
    ed.wait(10)
    print("editor: up after 15 s")

p = subprocess.Popen([EXE, "--lightview", "--ipc"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.PIPE, creationflags=0x08000000 if os.name == "nt" else 0)
q = queue.Queue()


def reader():
    for raw in p.stdout:
        try:
            q.put(json.loads(raw.decode("utf-8")))
        except ValueError:
            q.put({"event": "text", "text": raw.decode("utf-8", "replace")})
    q.put({"event": "closed"})


threading.Thread(target=reader, daemon=True).start()


def send(obj):
    try:
        p.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
        p.stdin.flush()
    except OSError:
        pass


def wait_for(pred, sec):
    end = time.time() + sec
    while time.time() < end:
        try:
            m = q.get(timeout=0.5)
        except queue.Empty:
            continue
        print("  viewer:", m)
        if pred(m):
            return m
    return None


ready = wait_for(lambda m: m.get("event") in ("ready", "closed"), 90)
if not ready or ready.get("event") != "ready":
    err = p.stderr.read().decode("utf-8", "replace")[-1500:] if p.poll() is not None else "still running, no ready"
    fails.append("the viewer never said ready: %s" % err)
else:
    time.sleep(3)
    shot = os.path.join(OUT, "linux viewer empty.png")
    send({"cmd": "shot", "path": shot})
    s = wait_for(lambda m: m.get("event") in ("shot", "closed"), 60)
    if not s or s.get("event") != "shot" or not os.path.isfile(shot) or os.path.getsize(shot) < 2000:
        fails.append("no picture from the viewer")
    else:
        from PIL import Image
        import numpy as np
        a = np.asarray(Image.open(shot).convert("RGB")).astype(int)
        text_px = int(((a[:, :, 0] > 180) & (a[:, :, 1] > 170)).sum())
        print("picture: %s, %dx%d, bright text pixels %d" % (shot, a.shape[1], a.shape[0], text_px))
        if text_px < 200:
            fails.append("the overlay text did not draw (%d bright pixels)" % text_px)
    send({"cmd": "quit"})
try:
    p.wait(15)
except subprocess.TimeoutExpired:
    p.kill()
if p.poll() is not None:
    print("viewer stderr:", p.stderr.read().decode("utf-8", "replace")[-3000:])
logf = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
                    "LightPlacerViewer", "viewer log.txt")
if os.path.isfile(logf):
    print("viewer log:", open(logf, encoding="utf-8", errors="replace").read()[-3000:])
print("FAIL:\n  " + "\n  ".join(fails) if fails else "PASS")
sys.exit(1 if fails else 0)
