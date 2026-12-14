"""
Bethesda archive (BSA) reader for Skyrim LE (version 104, zlib) and Skyrim SE
(version 105, LZ4 frames). Reads the directory once into a dict, then pulls
single files on demand. Layout per UESP "Skyrim Mod:Archive File Format".
"""
from __future__ import annotations

import mmap
import os
import struct
import threading
import zlib

try:
    import lz4.frame as _lz4f
except ImportError:          # pragma: no cover - lz4 ships with the viewer
    _lz4f = None

ARCH_DIR_NAMES = 0x1
ARCH_FILE_NAMES = 0x2
ARCH_COMPRESSED = 0x4
ARCH_EMBED_NAMES = 0x100


class BsaError(Exception):
    pass


class Bsa:
    def __init__(self, path: str):
        self.path = path
        self.files: dict[str, tuple[int, int, bool]] = {}
        self._lock = threading.Lock()
        self._fh = None
        self._mm = None
        with open(path, "rb") as f:
            head = f.read(36)
            if len(head) < 36 or head[:4] != b"BSA\x00":
                raise BsaError("not a BSA: %s" % path)
            (self.version, offset, self.flags, nfolders, nfiles,
             folder_name_len, file_name_len, _ff) = struct.unpack_from("<IIIIIIIH", head, 4)
            if self.version not in (103, 104, 105):
                raise BsaError("BSA version %d is not Skyrim's" % self.version)
            f.seek(offset)
            rec_size = 24 if self.version == 105 else 16
            folders = []
            raw = f.read(rec_size * nfolders)
            for k in range(nfolders):
                if self.version == 105:
                    _h, count, _pad, foff = struct.unpack_from("<QIIQ", raw, k * 24)
                else:
                    _h, count, foff = struct.unpack_from("<QII", raw, k * 16)
                folders.append(count)
            # file record blocks
            names_present = bool(self.flags & ARCH_DIR_NAMES)
            # only the directory: folder name prefixes + names, file records, file names
            dir_len = 16 * nfiles + file_name_len
            if names_present:
                dir_len += nfolders + folder_name_len
            blob = f.read(dir_len)
            if len(blob) < dir_len:
                raise BsaError("BSA directory cut short: %s" % path)
        pos = 0
        entries = []
        for count in folders:
            folder = ""
            if names_present:
                ln = blob[pos]
                folder = blob[pos + 1:pos + ln].split(b"\x00", 1)[0].decode("cp1252", "replace")
                pos += 1 + ln
            for _ in range(count):
                _h, size, foff = struct.unpack_from("<QII", blob, pos)
                pos += 16
                entries.append((folder, size, foff))
        names = []
        if self.flags & ARCH_FILE_NAMES:
            names = blob[pos:pos + file_name_len].split(b"\x00")
        default_comp = bool(self.flags & ARCH_COMPRESSED)
        for i, (folder, size, foff) in enumerate(entries):
            if i >= len(names):
                break
            name = names[i].decode("cp1252", "replace")
            comp = default_comp ^ bool(size & 0x40000000)
            size &= 0x3FFFFFFF
            key = (folder.replace("/", "\\").strip("\\") + "\\" + name).lower()
            self.files[key] = (foff, size, comp)

    def __contains__(self, path: str) -> bool:
        return norm(path) in self.files

    def read(self, path: str) -> bytes:
        key = norm(path)
        foff, size, comp = self.files[key]
        mm = self._mm
        if mm is None:
            with self._lock:
                if self._mm is None:
                    self._fh = open(self.path, "rb")
                    self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
                mm = self._mm
        data = mm[foff:foff + size]
        p = 0
        if self.flags & ARCH_EMBED_NAMES and self.version >= 104:
            p = 1 + data[0]
        if comp:
            orig = struct.unpack_from("<I", data, p)[0]
            payload = data[p + 4:]
            if self.version == 105:
                if _lz4f is None:
                    raise BsaError("lz4 module missing")
                out = _lz4f.decompress(payload)
            else:
                out = zlib.decompress(payload)
            if len(out) != orig:
                raise BsaError("decompressed size mismatch in %s" % path)
            return out
        return data[p:]

    def close(self):
        with self._lock:
            if self._mm is not None:
                self._mm.close()
                self._mm = None
            if self._fh:
                self._fh.close()
                self._fh = None


def norm(path: str) -> str:
    p = path.replace("/", "\\").lower().strip()
    while p.startswith(".\\"):
        p = p[2:]
    return p.lstrip("\\")


def open_bsa(path: str) -> Bsa | None:
    try:
        if os.path.getsize(path) < 36:
            return None
        return Bsa(path)
    except (OSError, BsaError, struct.error, IndexError):
        return None
