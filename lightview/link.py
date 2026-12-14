"""
The editor's side of the 3D viewer: starts the viewer process, keeps it fed with
the loaded Light Placer files (and every edit, as it is made, before saving),
and passes back a light clicked in 3D. Tk is only touched on the Tk thread; the
pipe is written and read by two small threads.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading


def viewer_command() -> list[str]:
    if getattr(sys, "frozen", False):            # the packed editor carries the viewer
        return [sys.executable, "--lightview", "--ipc"]
    main = os.path.abspath(sys.modules["__main__"].__file__)
    exe = sys.executable
    if os.path.basename(exe).lower() == "python.exe":
        w = os.path.join(os.path.dirname(exe), "pythonw.exe")
        if os.path.isfile(w):
            exe = w
    return [exe, main, "--lightview", "--ipc"]


def log_path() -> str:
    """Beside the viewer's caches: %LOCALAPPDATA%\\LightPlacerViewer on Windows, the user's cache
    folder on Linux (never the home folder, which the first Linux builds' cleanup empties)."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    d = os.path.join(base, "LightPlacerViewer")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "viewer log.txt")


class ViewerLink:
    def __init__(self, tk_root, get_files, get_settings, on_event):
        """get_files() -> {path: data} of every loaded file; get_settings() -> data source
        dict; on_event(dict) runs on the Tk thread for each viewer message."""
        self.root = tk_root
        self.get_files = get_files
        self.get_settings = get_settings
        self.on_event = on_event
        self.proc = None
        self.out_q: queue.Queue = queue.Queue()
        self.in_q: queue.Queue = queue.Queue()
        self.pending: set = set()
        self.flush_job = None
        self.poll_job = None
        self.can_flush = lambda: True
        self.last_command = None
        self.opened = False              # False while only warm-started (window hidden)

    # -- process -----------------------------------------------------------------

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, hidden: bool = False) -> bool:
        """hidden: a warm start - the viewer reads the load order with its window hidden, so the
        first Open 3D Viewer shows the scene at once."""
        if self.running():
            return True
        try:
            err = open(log_path(), "a", encoding="utf-8")
            self.log_start = err.tell()
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            self.last_command = viewer_command() + (["--start-hidden"] if hidden else [])
            self.opened = not hidden
            env = dict(os.environ)
            # a packed (PyInstaller) program starting itself must start as a new program,
            # not as a second copy tied to this one's unpacked files
            if not env.get("LIGHTEDITOR_NO_RESET"):          # test switch: the old start, to compare
                env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
            self.proc = subprocess.Popen(self.last_command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=err, creationflags=flags, env=env)
            err.close()
        except OSError as e:
            self.proc = None
            self.on_event({"event": "error", "text": "could not start the 3D viewer: %s" % e})
            return False
        self.out_q = queue.Queue()
        threading.Thread(target=self._writer, args=(self.proc, self.out_q), daemon=True).start()
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()
        self.send({"cmd": "source", **self.get_settings()})
        self.send_dataset()
        if self.poll_job is None:
            self.poll_job = self.root.after(100, self._poll)
        return True

    def stop(self):
        if self.running():
            self.send({"cmd": "quit"})
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def _writer(self, proc, q):
        while True:
            line = q.get()
            if line is None:
                break
            try:
                proc.stdin.write(line)
                proc.stdin.flush()
            except (OSError, ValueError):
                break

    def _reader(self, proc):
        for raw in proc.stdout:
            try:
                self.in_q.put(json.loads(raw.decode("utf-8", "replace")))
            except ValueError:
                continue
        self.in_q.put({"event": "closed"})

    def _poll(self):
        self.poll_job = None
        while True:
            try:
                msg = self.in_q.get_nowait()
            except queue.Empty:
                break
            try:
                self.on_event(msg)
            except Exception:       # a viewer message must never break the editor
                pass
        if self.running() or not self.in_q.empty():
            self.poll_job = self.root.after(100, self._poll)

    # -- messages ------------------------------------------------------------------

    def send(self, obj):
        if self.running():
            self.out_q.put((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))

    def send_dataset(self):
        if self.running():
            self.pending.clear()
            files = {str(p): d for p, d in self.get_files().items()}
            self.send({"cmd": "dataset", "files": files})

    def file_changed(self, path):
        """An edit in memory: pass the file on shortly (edits come in bursts)."""
        if not self.running():
            return
        self.pending.add(path)
        if self.flush_job is None:
            self.flush_job = self.root.after(250, self._flush)

    def _flush(self):
        self.flush_job = None
        if not self.can_flush():                 # the editor's worker is changing data
            self.flush_job = self.root.after(250, self._flush)
            return
        files = self.get_files()
        for p in list(self.pending):
            self.send({"cmd": "file", "path": str(p), "data": files.get(p)})
        self.pending.clear()

    def show(self, path, entry, light):
        if not self.start():
            return
        self.opened = True
        if self.pending:
            self._flush()
        self._let_viewer_come_forward()
        self.send({"cmd": "show", "path": str(path), "entry": int(entry),
                   "light": None if light is None else int(light)})

    def _let_viewer_come_forward(self):
        """The user asked for the 3D view (a double-click, View in 3D, Open 3D Viewer): Windows lets only
        the program in front hand the front to another one, so the editor hands it to the viewer."""
        if os.name != "nt" or self.proc is None:
            return
        try:
            import ctypes
            ctypes.windll.user32.AllowSetForegroundWindow(int(self.proc.pid))
        except (OSError, AttributeError):
            pass

    def settings_changed(self):
        if self.running():
            self.send({"cmd": "source", **self.get_settings()})
