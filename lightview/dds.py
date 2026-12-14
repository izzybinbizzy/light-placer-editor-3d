"""
DDS textures to RGBA8 arrays, choosing the largest mip level no bigger than a cap
(so a 4K texture costs what a 1K one does). Block-compressed data (BC1-BC7) is
decoded by Pillow's C decoders; uncompressed 8-bit layouts are read with numpy.
"""
from __future__ import annotations

import io
import struct

import numpy as np
from PIL import DdsImagePlugin, Image

_DDS_READER = DdsImagePlugin      # named here so a lean packed build always carries it

DDPF_ALPHAPIXELS = 0x1
DDPF_FOURCC = 0x4
DDPF_RGB = 0x40
DDPF_LUMINANCE = 0x20000

# DXGI formats -> (block bytes, Pillow-understood fourcc / dxgi)
DXGI_BLOCK = {
    71: 8, 72: 8,          # BC1
    74: 16, 75: 16,        # BC2
    77: 16, 78: 16,        # BC3
    80: 8, 81: 8,          # BC4
    83: 16, 84: 16,        # BC5
    95: 16, 96: 16,        # BC6H
    98: 16, 99: 16,        # BC7
}
FOURCC_BLOCK = {b"DXT1": 8, b"DXT2": 16, b"DXT3": 16, b"DXT4": 16, b"DXT5": 16,
                b"ATI1": 8, b"BC4U": 8, b"BC4S": 8, b"ATI2": 16, b"BC5U": 16, b"BC5S": 16}
SRGB_TO_PLAIN = {72: 71, 75: 74, 78: 77, 99: 98}
DXGI_RGBA8 = {28, 29}       # R8G8B8A8
DXGI_BGRA8 = {87, 91}       # B8G8R8A8
DXGI_BGRX8 = {88, 93}


class DdsError(Exception):
    pass


def _mip_size(w, h, block, bpp):
    if block:
        return max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * block
    return w * h * bpp


# block formats a GL 3.3 driver takes as they are: DXGI / FourCC -> (GL internal format, bytes per block,
# BC4's one red channel shown as grey)
GL_BLOCK = {
    71: (0x83F1, 8, False), 72: (0x83F1, 8, False),          # BC1 (RGBA: its 1-bit alpha kept)
    74: (0x83F2, 16, False), 75: (0x83F2, 16, False),        # BC2
    77: (0x83F3, 16, False), 78: (0x83F3, 16, False),        # BC3
    80: (0x8DBB, 8, True), 81: (0x8DBC, 8, True),            # BC4 unorm / snorm
    83: (0x8DBD, 16, False), 84: (0x8DBE, 16, False),        # BC5
    98: (0x8E8C, 16, False), 99: (0x8E8C, 16, False),        # BC7 (sRGB twins read as plain, as the decode did)
    b"DXT1": (0x83F1, 8, False), b"DXT2": (0x83F2, 16, False), b"DXT3": (0x83F2, 16, False),
    b"DXT4": (0x83F3, 16, False), b"DXT5": (0x83F3, 16, False),
    b"ATI1": (0x8DBB, 8, True), b"BC4U": (0x8DBB, 8, True), b"BC4S": (0x8DBC, 8, True),
    b"ATI2": (0x8DBD, 16, False), b"BC5U": (0x8DBD, 16, False), b"BC5S": (0x8DBE, 16, False),
}


def compressed_levels(data: bytes, max_size: int = 1024):
    """A block-compressed 2D DDS as GPU-ready levels: (GL format, grey_from_red, [((w, h), bytes), ...]) from the
    largest mip no bigger than max_size down; None for anything the decode route must handle."""
    if len(data) < 128 or data[:4] != b"DDS ":
        return None
    height, width = struct.unpack_from("<2I", data, 12)
    mips = max(1, struct.unpack_from("<I", data, 28)[0])
    pf_flags, fourcc = struct.unpack_from("<I4s", data, 80)
    caps2 = struct.unpack_from("<I", data, 112)[0]
    if caps2 & 0x200 or not pf_flags & DDPF_FOURCC or not width or not height:
        return None                                      # cubemaps, uncompressed layouts
    offset = 128
    key = fourcc
    if fourcc == b"DX10":
        if len(data) < 148:
            return None
        dxgi, dim, _misc, asize, _misc2 = struct.unpack_from("<5I", data, 128)
        if dim != 3 or asize > 1:                        # only plain 2D textures
            return None
        key, offset = dxgi, 148
    spec = GL_BLOCK.get(key)
    if spec is None:
        return None
    fmt, block, grey = spec
    levels = []
    w, h, off = width, height, offset
    for _k in range(mips):
        n = max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * block
        if off + n > len(data):
            break
        if max(w, h) <= max_size or _k == mips - 1:
            levels.append(((w, h), data[off:off + n]))
        off += n
        w, h = max(1, w // 2), max(1, h // 2)
    if not levels or max(levels[0][0]) > max_size * 2:
        return None                                      # no stored mip near the size cap: decode and reduce
    return fmt, grey, levels


def load_dds(data: bytes, max_size: int = 1024):
    """-> (rgba uint8 array (h, w, 4), info dict); never larger than max_size."""
    a, info = _load(data, max_size)
    f = 1
    while max(a.shape[0], a.shape[1]) // f > max_size:
        f *= 2
    if f > 1:
        a = np.ascontiguousarray(a[::f, ::f])
    return a, info


def _load(data: bytes, max_size: int):
    if len(data) < 128 or data[:4] != b"DDS ":
        raise DdsError("not a DDS file")
    (size, flags, height, width, pitch, depth, mips) = struct.unpack_from("<7I", data, 4)
    pf_flags, fourcc = struct.unpack_from("<I4s", data, 80)
    bitcount, rmask, gmask, bmask, amask = struct.unpack_from("<5I", data, 88)
    caps2 = struct.unpack_from("<I", data, 112)[0]
    offset = 128
    dxgi = None
    if pf_flags & DDPF_FOURCC and fourcc == b"DX10":
        dxgi, _dim, _misc, _asize, _misc2 = struct.unpack_from("<5I", data, 128)
        offset = 148
    mips = max(1, mips)
    block = 0
    bpp = 0
    kind = None
    if dxgi is not None:
        if dxgi in DXGI_BLOCK:
            block = DXGI_BLOCK[dxgi]
            kind = "block"
        elif dxgi in DXGI_RGBA8 | DXGI_BGRA8 | DXGI_BGRX8:
            bpp = 4
            kind = "rgba8" if dxgi in DXGI_RGBA8 else ("bgra8" if dxgi in DXGI_BGRA8 else "bgrx8")
        elif dxgi in (61,):          # R8_UNORM
            bpp = 1
            kind = "r8"
        elif dxgi in (49,):          # R8G8_UNORM
            bpp = 2
            kind = "rg8"
        else:
            raise DdsError("DXGI format %d not supported" % dxgi)
    elif pf_flags & DDPF_FOURCC:
        if fourcc not in FOURCC_BLOCK:
            raise DdsError("FourCC %r not supported" % fourcc)
        block = FOURCC_BLOCK[fourcc]
        kind = "block"
    elif pf_flags & (DDPF_RGB | DDPF_LUMINANCE):
        bpp = bitcount // 8
        kind = "masks"
    else:
        raise DdsError("unknown DDS pixel format")
    # pick a mip level
    level = 0
    w, h = width, height
    off = offset
    while level < mips - 1 and max(w, h) > max_size:
        off += _mip_size(w, h, block, bpp)
        w, h = max(1, w // 2), max(1, h // 2)
        level += 1
    nbytes = _mip_size(w, h, block, bpp)
    chunk = data[off:off + nbytes]
    if len(chunk) < nbytes:
        raise DdsError("DDS data cut short")
    info = {"width": width, "height": height, "level": level, "mips": mips,
            "format": (dxgi if dxgi is not None else fourcc.decode("ascii", "replace")),
            "cubemap": bool(caps2 & 0x200)}
    if kind == "block":
        # hand Pillow a one-level DDS of the chosen mip; sRGB twins carry the same
        # blocks, so they are labelled as their plain format (Pillow lacks some)
        hdr = bytearray(data[:offset])
        struct.pack_into("<I", hdr, 12, h)
        struct.pack_into("<I", hdr, 16, w)
        struct.pack_into("<I", hdr, 28, 1)
        struct.pack_into("<I", hdr, 20, nbytes)
        if dxgi is not None:
            struct.pack_into("<I", hdr, 128, SRGB_TO_PLAIN.get(dxgi, dxgi))
        img = Image.open(io.BytesIO(bytes(hdr) + chunk))
        img.load()
        if img.size != (w, h):
            img = img.resize((w, h))
        if max(w, h) > max_size:           # no mip small enough was stored
            f = 1
            while max(w, h) // (f * 2) >= max_size and f < 64:
                f *= 2
            if max(w, h) // f > max_size:
                f *= 2
            img = img.convert("RGBA").reduce(f)
            info["level"] = "reduced x%d" % f
        rgba = np.asarray(img.convert("RGBA"))
        if (dxgi in (80, 81) or fourcc in (b"ATI1", b"BC4U", b"BC4S")):
            g = rgba[:, :, 0]
            rgba = np.dstack([g, g, g, np.full_like(g, 255)])
        return rgba, info
    raw = np.frombuffer(chunk, dtype=np.uint8)
    if kind == "rgba8":
        return raw.reshape(h, w, 4).copy(), info
    if kind in ("bgra8", "bgrx8"):
        a = raw.reshape(h, w, 4)[:, :, [2, 1, 0, 3]].copy()
        if kind == "bgrx8":
            a[:, :, 3] = 255
        return a, info
    if kind == "r8":
        g = raw.reshape(h, w)
        return np.dstack([g, g, g, np.full_like(g, 255)]), info
    if kind == "rg8":
        rg = raw.reshape(h, w, 2)
        return np.dstack([rg[:, :, 0], rg[:, :, 1], np.zeros_like(rg[:, :, 0]),
                          np.full_like(rg[:, :, 0], 255)]), info
    # bit masks (L8, A8L8, RGB565, ARGB8888, RGB888 ...)
    if bpp not in (1, 2, 3, 4):
        raise DdsError("%d-bit DDS not supported" % bitcount)
    if bpp == 3:
        px = raw.reshape(h, w, 3).astype(np.uint32)
        val = px[:, :, 0] | (px[:, :, 1] << 8) | (px[:, :, 2] << 16)
    else:
        val = np.frombuffer(chunk, dtype={1: np.uint8, 2: "<u2", 4: "<u4"}[bpp]).reshape(h, w).astype(np.uint32)

    def chan(mask, default):
        if not mask:
            return np.full((h, w), default, np.uint8)
        shift = (mask & -mask).bit_length() - 1
        top = mask >> shift
        return ((((val & mask) >> shift) * 255) // top).astype(np.uint8)

    if pf_flags & DDPF_LUMINANCE:
        lum = chan(rmask, 255)
        alpha = chan(amask, 255) if pf_flags & DDPF_ALPHAPIXELS else np.full((h, w), 255, np.uint8)
        return np.dstack([lum, lum, lum, alpha]), info
    alpha = chan(amask, 255) if (pf_flags & DDPF_ALPHAPIXELS and amask) else np.full((h, w), 255, np.uint8)
    return np.dstack([chan(rmask, 0), chan(gmask, 0), chan(bmask, 0), alpha]), info
