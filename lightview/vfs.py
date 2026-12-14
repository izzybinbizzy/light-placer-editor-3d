"""
The game's data as Skyrim SE sees it, for a Mod Organizer 2 profile or a plain
Data folder:

- loose files always beat archives; among loose files the higher MO2 priority
  wins (overwrite, then modlist.txt top to bottom, then the game's Data folder);
- archives load in this order, later winning: the INI archive lists
  (sResourceArchiveList / sResourceArchiveList2), then for every active plugin in
  load order "<plugin>.bsa" and "<plugin> - Textures.bsa";
- the plugin load order: the five base masters, Skyrim.ccc's Creation Club
  plugins, then the profile's enabled plugins in loadorder.txt order.

Directory listings and archive directories are read once and cached, so a file
lookup is a few dictionary hits.
"""
from __future__ import annotations

import configparser
import os
import pickle
import re
import threading
from dataclasses import dataclass, field

from . import bsa as bsamod

BASE_MASTERS = ["Skyrim.esm", "Update.esm", "Dawnguard.esm", "HearthFires.esm", "Dragonborn.esm"]
DEFAULT_ARCHIVES_1 = ["Skyrim - Misc.bsa", "Skyrim - Shaders.bsa", "Skyrim - Interface.bsa",
                      "Skyrim - Animations.bsa", "Skyrim - Meshes0.bsa", "Skyrim - Meshes1.bsa",
                      "Skyrim - Sounds.bsa"]
DEFAULT_ARCHIVES_2 = ["Skyrim - Voices_en0.bsa", "Skyrim - Textures0.bsa", "Skyrim - Textures1.bsa",
                      "Skyrim - Textures2.bsa", "Skyrim - Textures3.bsa", "Skyrim - Textures4.bsa",
                      "Skyrim - Textures5.bsa", "Skyrim - Textures6.bsa", "Skyrim - Textures7.bsa",
                      "Skyrim - Textures8.bsa", "Skyrim - Patch.bsa"]


def cache_dir() -> str:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    else:                                   # Linux: the user's cache folder, not the home folder
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    d = os.path.join(base, "LightPlacerViewer")
    if not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)
        if os.name != "nt":                 # the first Linux builds kept it in the home folder
            _drop_home_cache(os.path.join(os.path.expanduser("~"), "LightPlacerViewer"), d)
    return d


def _drop_home_cache(old: str, new: str):
    """Remove the cache the first Linux builds left in ~/LightPlacerViewer (only our own files)."""
    if not os.path.isdir(old) or os.path.abspath(old) == os.path.abspath(new):
        return
    import shutil
    ours = ("plugin index v", "archive index v", "refs", "viewer log")
    if all(name.startswith(ours) for name in os.listdir(old)):
        shutil.rmtree(old, ignore_errors=True)


SKYRIM_SE_APPID = "489830"


def _wine_prefix_of(path: str) -> str | None:
    """The Wine / Proton prefix (the folder holding drive_c) a Linux path sits in."""
    p = os.path.abspath(path)
    while True:
        if os.path.isdir(os.path.join(p, "drive_c")):
            return p
        nxt = os.path.dirname(p)
        if nxt == p:
            return None
        p = nxt


def _host_path(p: str, prefix: str | None = None) -> str:
    """A path MO2 wrote, as this system opens it. On Windows unchanged; under Wine
    'Z:\\home\\x' is '/home/x' and another drive letter is that prefix's dosdevices link."""
    if not p or os.name == "nt":
        return p
    m = re.match(r"^([A-Za-z]):[\\/]*(.*)$", p)
    if not m:
        return p.replace("\\", "/")
    drive, rest = m.group(1).lower(), m.group(2).replace("\\", "/")
    if drive == "z":
        return "/" + rest
    if prefix:
        dev = os.path.join(prefix, "dosdevices", drive + ":")
        root = os.path.realpath(dev) if os.path.exists(dev) else os.path.join(prefix, "drive_" + drive)
        return os.path.join(root, rest)
    return p.replace("\\", "/")


def _game_user_dirs(game_dir: str, near: str | None = None) -> tuple[str, str]:
    """Where Skyrim keeps Plugins.txt / loadorder.txt and its INIs: on Windows
    %LOCALAPPDATA% and Documents; on Linux inside the game's Proton prefix
    (steamapps/compatdata/489830/pfx) or the Wine prefix MO2 runs in."""
    if os.name == "nt":
        return (os.path.join(os.environ.get("LOCALAPPDATA", ""), "Skyrim Special Edition"),
                os.path.join(os.path.expanduser("~"), "Documents", "My Games", "Skyrim Special Edition"))
    prefixes = []
    if game_dir:
        steamapps = os.path.dirname(os.path.dirname(os.path.abspath(game_dir.rstrip("/"))))
        prefixes.append(os.path.join(steamapps, "compatdata", SKYRIM_SE_APPID, "pfx"))
    if near:
        pre = _wine_prefix_of(near)
        if pre:
            prefixes.append(pre)
    for pre in prefixes:
        users = os.path.join(pre, "drive_c", "users")
        if not os.path.isdir(users):
            continue
        for u in ["steamuser"] + sorted(os.listdir(users)):
            local = os.path.join(users, u, "AppData", "Local", "Skyrim Special Edition")
            if os.path.isdir(local):
                return local, os.path.join(users, u, "Documents", "My Games", "Skyrim Special Edition")
    return "", ""


def _ini_value(raw: str) -> str:
    """MO2 writes paths as @ByteArray(...) with doubled backslashes."""
    raw = raw.strip()
    m = re.fullmatch(r"@ByteArray\((.*)\)", raw)
    if m:
        raw = m.group(1)
    return raw.replace("\\\\", "\\").strip().strip('"')


def read_mo2_ini(ini_path: str) -> dict:
    vals = {}
    with open(ini_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if "=" in line and not line.lstrip().startswith(("[", ";", "#")):
                k, v = line.split("=", 1)
                k = k.strip()
                if k not in vals:
                    vals[k] = _ini_value(v)
    prefix = None if os.name == "nt" else _wine_prefix_of(ini_path)

    def norm(v):
        return v.replace("/", "\\") if os.name == "nt" else _host_path(v, prefix)

    base = norm(vals.get("base_directory", "")) or norm(os.path.dirname(ini_path))

    def sub(key, default):
        v = vals.get(key, "")
        if not v:
            return default
        return norm(v).replace("%BASE_DIR%", base)

    return {
        "ini": ini_path,
        "base": base,
        "mods": sub("mod_directory", os.path.join(base, "mods")),
        "profiles": sub("profiles_directory", os.path.join(base, "profiles")),
        "overwrite": sub("overwrite_directory", os.path.join(base, "overwrite")),
        "game": norm(vals.get("gamePath", "")),
        "profile": vals.get("selected_profile", ""),
        "game_name": vals.get("gameName", ""),
    }


def find_mo2_for_path(path: str) -> dict | None:
    """If `path` sits inside an MO2 instance's mods / overwrite folder, find that
    instance's ModOrganizer.ini (in the instance folder, any folder above it whose
    ini names it as base_directory, or %LOCALAPPDATA%\\ModOrganizer\\*)."""
    p = os.path.abspath(path)
    parts = p.split(os.sep)
    base = None
    for i in range(len(parts) - 1, 0, -1):
        if parts[i].lower() in ("mods", "overwrite"):
            base = os.sep.join(parts[:i])
            break
    if not base:
        return None
    candidates = [os.path.join(base, "ModOrganizer.ini")]
    up = base
    for _ in range(6):
        nxt = os.path.dirname(up)
        if nxt == up:
            break
        up = nxt
        candidates.append(os.path.join(up, "ModOrganizer.ini"))
    la = os.environ.get("LOCALAPPDATA")
    if la and os.path.isdir(os.path.join(la, "ModOrganizer")):
        for d in os.listdir(os.path.join(la, "ModOrganizer")):
            candidates.append(os.path.join(la, "ModOrganizer", d, "ModOrganizer.ini"))
    for c in candidates:
        if os.path.isfile(c):
            try:
                info = read_mo2_ini(c)
            except OSError:
                continue
            if os.path.normcase(os.path.abspath(info["base"])) == os.path.normcase(base):
                return info
    return None


def find_data_for_path(path: str) -> str | None:
    """A Data folder above `path` (…\\Data\\LightPlacer\\x.json)."""
    p = os.path.abspath(path)
    while True:
        nxt = os.path.dirname(p)
        if nxt == p:
            return None
        if os.path.basename(nxt).lower() == "data" and os.path.basename(p).lower() == "lightplacer":
            return nxt
        p = nxt


class _DirCache:
    """Case-insensitive cached directory listings for one root folder."""

    __slots__ = ("root", "listings")

    def __init__(self, root: str):
        self.root = root
        self.listings: dict[str, dict[str, str] | None] = {}

    def _list(self, rel: str):
        if rel in self.listings:
            return self.listings[rel]
        full = os.path.join(self.root, rel) if rel else self.root
        try:
            with os.scandir(full) as it:
                d = {e.name.lower(): e.name for e in it}
        except OSError:
            d = None
        self.listings[rel] = d
        return d

    def find(self, relpath: str) -> str | None:
        parts = [x for x in relpath.split("\\") if x]
        cur = ""
        real = []
        for k, part in enumerate(parts):
            listing = self._list(cur)
            if not listing:
                return None
            name = listing.get(part.lower())
            if name is None:
                return None
            real.append(name)
            cur = (cur + "\\" + part.lower()) if cur else part.lower()
        return os.path.join(self.root, *real) if real else None


@dataclass
class Origin:
    where: str                 # mod name / folder / archive name
    kind: str                  # "loose" | "archive"
    full: str                  # file path or archive path


@dataclass
class DataSource:
    label: str
    loose_roots: list = field(default_factory=list)       # [(name, folder)] highest priority first
    archive_names: list = field(default_factory=list)     # archive file names, lowest priority first
    plugins: list = field(default_factory=list)           # [plugin file name] in load order
    problems: list = field(default_factory=list)

    def __post_init__(self):
        self._caches = [(n, _DirCache(r)) for n, r in self.loose_roots]
        self._archives: list | None = None
        self._arch_lock = threading.Lock()
        self._bsa_open: dict[str, bsamod.Bsa | None] = {}
        self._top: dict | None = None

    # -- loose ---------------------------------------------------------------

    def _top_level(self) -> dict:
        """Files at the top of every loose root merged by priority: plugins and archives
        live there, so their lookups are one dictionary hit."""
        if self._top is None:
            top = {}
            for name, dc in reversed(self._caches):          # lowest first, higher overwrite
                listing = dc._list("")
                if not listing:
                    continue
                for low, real in listing.items():
                    top[low] = (name, os.path.join(dc.root, real))
            self._top = top
        return self._top

    def find_loose(self, relpath: str):
        rel = bsamod.norm(relpath)
        if "\\" not in rel:
            hit = self._top_level().get(rel)
            if hit and os.path.isfile(hit[1]):
                return Origin(hit[0], "loose", hit[1])
            return None
        for name, dc in self._caches:
            hit = dc.find(rel)
            if hit and os.path.isfile(hit):
                return Origin(name, "loose", hit)
        return None

    # -- archives --------------------------------------------------------------

    def archives(self) -> list:
        """[(archive name, archive path)] highest priority first."""
        with self._arch_lock:
            if self._archives is None:
                found = []
                seen = set()
                for an in self.archive_names:
                    if an.lower() in seen:
                        continue
                    o = self.find_loose(an)
                    if o:
                        seen.add(an.lower())
                        found.append((an, o.full))
                self._archives = list(reversed(found))
            return self._archives

    def _bsa(self, path: str):
        b = self._bsa_open.get(path, False)
        if b is False:
            b = _BSA_INDEX.get(path)
            self._bsa_open[path] = b
        return b

    def find(self, relpath: str):
        o = self.find_loose(relpath)
        if o:
            return o
        key = bsamod.norm(relpath)
        for an, ap in self.archives():
            b = self._bsa(ap)
            if b is not None and key in b.files:
                return Origin(an, "archive", ap)
        return None

    def read(self, relpath: str):
        """(bytes, Origin) or (None, None)."""
        o = self.find(relpath)
        if o is None:
            return None, None
        try:
            if o.kind == "loose":
                with open(o.full, "rb") as f:
                    return f.read(), o
            return self._bsa(o.full).read(relpath), o
        except (OSError, bsamod.BsaError, KeyError, ValueError) as e:
            self.problems.append("could not read %s: %s" % (relpath, e))
            return None, None

    def list_loose(self, reldir: str) -> dict:
        """A loose folder as the game sees it: {name lower: (real name, full path)} over every loose root,
        the higher priority winning a name both hold (archives are not looked into)."""
        parts = [p.lower() for p in bsamod.norm(reldir).split("\\") if p]
        out = {}
        for _name, dc in reversed(self._caches):          # lowest first, higher overwrite
            cur = ""
            ok = True
            for part in parts:
                listing = dc._list(cur)
                if not listing or part not in listing:
                    ok = False
                    break
                cur = (cur + "\\" + part) if cur else part
            listing = dc._list(cur) if ok else None
            if not listing:
                continue
            base = dc.find(cur) if cur else dc.root
            if not base:
                continue
            for low, real in listing.items():
                out[low] = (real, os.path.join(base, real))
        return out

    def plugin_path(self, plugin: str):
        o = self.find_loose(plugin)
        return o.full if o else None

    def preload_archives(self):
        for _an, ap in self.archives():
            self._bsa(ap)
        _BSA_INDEX.save()


class _BsaIndexCache:
    """Process-wide archive directories, kept on disk between runs keyed by size + time."""

    def __init__(self):
        self.lock = threading.Lock()
        self.mem: dict[str, bsamod.Bsa | None] = {}
        self.disk: dict | None = None
        self.dirty = False
        self.path = os.path.join(cache_dir(), "archive index v1.pickle")

    def _load_disk(self):
        if self.disk is None:
            try:
                with open(self.path, "rb") as f:
                    self.disk = pickle.load(f)
            except Exception:
                self.disk = {}

    def get(self, path: str):
        with self.lock:
            if path in self.mem:
                return self.mem[path]
            self._load_disk()
            try:
                st = os.stat(path)
                sig = (st.st_size, st.st_mtime_ns)
            except OSError:
                self.mem[path] = None
                return None
            hit = self.disk.get(path)
            b = None
            if hit and hit[0] == sig:
                b = bsamod.Bsa.__new__(bsamod.Bsa)
                b.path = path
                b.version, b.flags, b.files = hit[1], hit[2], hit[3]
                b._lock = threading.Lock()
                b._fh = None
                b._mm = None
            else:
                b = bsamod.open_bsa(path)
                if b is not None:
                    self.disk[path] = (sig, b.version, b.flags, b.files)
                    self.dirty = True
            self.mem[path] = b
            return b

    def save(self):
        with self.lock:
            if not self.dirty or self.disk is None:
                return
            tmp = self.path + ".tmp"
            try:
                with open(tmp, "wb") as f:
                    pickle.dump(self.disk, f, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp, self.path)
                self.dirty = False
            except OSError:
                pass


_BSA_INDEX = _BsaIndexCache()


# ---------------------------------------------------------------------------
# building a source

def _read_lines(path: str) -> list[str]:
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
            return [ln.rstrip("\r\n") for ln in f]
    except OSError:
        return []


def _archive_lists(ini_paths: list[str]) -> tuple[list, list]:
    a1, a2 = None, None
    for ip in ini_paths:
        if not os.path.isfile(ip):
            continue
        cp = configparser.ConfigParser(strict=False, interpolation=None, allow_no_value=True)
        cp.optionxform = str.lower
        try:
            cp.read(ip, encoding="utf-8-sig")
        except (configparser.Error, UnicodeDecodeError, OSError):
            try:
                cp.read(ip, encoding="cp1252")
            except (configparser.Error, OSError):
                continue
        if cp.has_section("Archive"):
            if a1 is None and cp.has_option("Archive", "sresourcearchivelist"):
                a1 = [x.strip() for x in cp.get("Archive", "sresourcearchivelist").split(",") if x.strip()]
            if a2 is None and cp.has_option("Archive", "sresourcearchivelist2"):
                a2 = [x.strip() for x in cp.get("Archive", "sresourcearchivelist2").split(",") if x.strip()]
    return (a1 if a1 is not None else DEFAULT_ARCHIVES_1,
            a2 if a2 is not None else DEFAULT_ARCHIVES_2)


def _load_order(plugins_txt: str, loadorder_txt: str, find_plugin) -> list[str]:
    enabled = []
    for ln in _read_lines(plugins_txt):
        s = ln.strip()
        if s.startswith("*"):
            enabled.append(s[1:].strip())
    order = [ln.strip() for ln in _read_lines(loadorder_txt) if ln.strip() and not ln.startswith("#")]
    en_low = {e.lower() for e in enabled}
    implicit = [m for m in BASE_MASTERS if find_plugin(m)]
    ccc = []
    # Creation Club plugins listed in Skyrim.ccc load right after the base masters when present
    for name in getattr(find_plugin, "ccc", []):
        if find_plugin(name):
            ccc.append(name)
    out, seen = [], set()
    for p in implicit + ccc:
        if p.lower() not in seen:
            seen.add(p.lower())
            out.append(p)
    for p in order:
        if p.lower() in en_low and p.lower() not in seen:
            seen.add(p.lower())
            out.append(p)
    for p in enabled:
        if p.lower() not in seen:
            seen.add(p.lower())
            out.append(p)
    return [p for p in out if find_plugin(p)]


def _archives_for_plugins(plugins: list[str]) -> list[str]:
    out = []
    for p in plugins:
        stem = os.path.splitext(p)[0]
        out.append(stem + ".bsa")
        out.append(stem + " - Textures.bsa")
    return out


def from_mo2(ini_path: str, profile: str | None = None) -> DataSource:
    info = read_mo2_ini(ini_path)
    prof = profile or info["profile"]
    pdir = os.path.join(info["profiles"], prof)
    problems = []
    if not os.path.isdir(pdir):
        problems.append("MO2 profile folder not found: %s" % pdir)
    game_data = os.path.join(info["game"], "Data") if info["game"] else ""
    roots = []
    if os.path.isdir(info["overwrite"]):
        roots.append(("Overwrite", info["overwrite"]))
    for ln in _read_lines(os.path.join(pdir, "modlist.txt")):
        if ln.startswith("+"):
            name = ln[1:]
            folder = os.path.join(info["mods"], name)
            if os.path.isdir(folder):
                roots.append((name, folder))
    if game_data and os.path.isdir(game_data):
        roots.append(("Skyrim Data", game_data))
    else:
        problems.append("game Data folder not found from MO2's gamePath")

    probe = DataSource("probe", roots)

    def find_plugin(name):
        return probe.find_loose(name) is not None

    find_plugin.ccc = [ln.strip() for ln in _read_lines(os.path.join(info["game"], "Skyrim.ccc")) if ln.strip()]
    plugins = _load_order(os.path.join(pdir, "plugins.txt"), os.path.join(pdir, "loadorder.txt"), find_plugin)
    local_ini = False
    for ln in _read_lines(os.path.join(pdir, "settings.ini")):
        if ln.lower().replace(" ", "").startswith("localsettings=true"):
            local_ini = True
    docs = _game_user_dirs(info["game"], ini_path)[1]
    inis = ([os.path.join(pdir, "skyrim.ini"), os.path.join(pdir, "skyrimcustom.ini")] if local_ini
            else [os.path.join(docs, "Skyrim.ini"), os.path.join(docs, "SkyrimCustom.ini")])
    a1, a2 = _archive_lists(inis)
    archives = a1 + a2 + _archives_for_plugins(plugins)
    ds = DataSource("MO2 %s / %s" % (os.path.basename(info["base"].rstrip("\\")), prof), roots, archives,
                    plugins, problems)
    ds._caches = probe._caches          # keep the listings already read
    ds.mo2 = info
    ds.profile = prof
    return ds


def from_data_folder(data_dir: str) -> DataSource:
    roots = [("Data", data_dir)]
    probe = DataSource("probe", roots)

    def find_plugin(name):
        return probe.find_loose(name) is not None

    game_dir = os.path.dirname(data_dir.rstrip("\\/"))
    find_plugin.ccc = [ln.strip() for ln in _read_lines(os.path.join(game_dir, "Skyrim.ccc")) if ln.strip()]
    local, docs = _game_user_dirs(game_dir)
    plugins = _load_order(os.path.join(local, "Plugins.txt"),
                          os.path.join(local, "loadorder.txt"), find_plugin)
    a1, a2 = _archive_lists([os.path.join(docs, "Skyrim.ini"), os.path.join(docs, "SkyrimCustom.ini")])
    ds = DataSource("Data folder %s" % data_dir, roots, a1 + a2 + _archives_for_plugins(plugins), plugins)
    ds._caches = probe._caches
    return ds


def auto_source(json_path: str | None, settings: dict | None = None) -> DataSource | None:
    """Pick the data source: an explicit setting wins, else the MO2 instance or Data
    folder the JSON file lives in. `extra_mod` (picture tests): one more mod folder on top of every other, its
    `extra_plugins` ("a.esp|b.esp") at the end of the load order - nothing is written anywhere."""
    settings = settings or {}
    if settings.get("extra_mod"):
        base = auto_source(json_path, {k: v for k, v in settings.items() if k not in ("extra_mod", "extra_plugins")})
        if base is None:
            return None
        mod = os.path.normpath(settings["extra_mod"])
        return DataSource(label=base.label + " + " + os.path.basename(mod),
                          loose_roots=[(os.path.basename(mod), mod)] + list(base.loose_roots),
                          archive_names=list(base.archive_names),
                          plugins=list(base.plugins) + [p for p in (settings.get("extra_plugins") or "").split("|") if p])
    if settings.get("mo2_ini") and os.path.isfile(settings["mo2_ini"]):
        return from_mo2(settings["mo2_ini"], settings.get("mo2_profile") or None)
    if settings.get("data_dir") and os.path.isdir(settings["data_dir"]):
        return from_data_folder(settings["data_dir"])
    if json_path:
        info = find_mo2_for_path(json_path)
        if info:
            return from_mo2(info["ini"], settings.get("mo2_profile") or None)
        d = find_data_for_path(json_path)
        if d:
            return from_data_folder(d)
    return None
