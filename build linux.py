"""Builds the one-file Linux program: the Light Placer Editor with its 3D viewer.

Run on Linux (the GitHub workflow .github/workflows/linux.yml does it): python "build linux.py"
Output: dist/Light Placer Editor 3D (the viewer is the same program started with --lightview).
The same exclusions as "build exe.py", but the window is the GLFW package (its own libglfw)
and the overlay text is Pillow's FreeType with the bundled DejaVu Sans (lightview/textft.py).
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = os.path.join(HERE, "lightview", "fonts")
args = [
    sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onefile", "--windowed",
    "--name", "Light Placer Editor 3D",
    "--distpath", os.path.join(HERE, "dist"),
    "--workpath", os.path.join(HERE, "build"),
    "--specpath", os.path.join(HERE, "build"),
    "--paths", HERE,
    "--collect-data", "customtkinter",
    "--collect-submodules", "glcontext",
    "--collect-binaries", "glfw",
    "--hidden-import", "lightview.app",
    "--hidden-import", "lightview.link",
    "--hidden-import", "lightview.textft",
    "--hidden-import", "PIL.PngImagePlugin",
    "--hidden-import", "PIL.DdsImagePlugin",
    "--add-data", os.path.join(FONTS, "DejaVuSans.ttf") + os.pathsep + "fonts",
    "--add-data", os.path.join(FONTS, "DejaVuSans-Bold.ttf") + os.pathsep + "fonts",
]
EXCLUDE = [
    "matplotlib", "scipy",
    "PIL._avif", "PIL.AvifImagePlugin", "PIL._webp", "PIL.WebPImagePlugin",
    "PIL._imagingcms", "PIL.ImageCms", "PIL.ImageQt",
    "numpy.random", "numpy.fft", "numpy.polynomial", "numpy.testing", "numpy.typing",
    "numpy.f2py", "numpy.ma", "numpy.matrixlib.tests",
    "ssl", "_ssl", "_hashlib", "http", "email", "xmlrpc",
    "unittest", "doctest", "pdb", "pydoc", "pydoc_data", "asyncio", "multiprocessing", "sqlite3",
    "unicodedata", "_zstd", "compression.zstd", "lzma", "_lzma", "bz2", "_bz2",
    "decimal", "_decimal", "_pydecimal", "xml", "pyexpat", "_elementtree",
    "numpy._core._multiarray_tests",
    "PIL.PdfParser", "PIL.ImageShow", "PIL.ImageDraw2",
    "lightview.win32window",
]
import PIL
_plugins = [f[:-3] for f in os.listdir(os.path.dirname(PIL.__file__))
            if f.endswith("ImagePlugin.py") and f[:-3] not in ("DdsImagePlugin", "PngImagePlugin")]
EXCLUDE += ["PIL." + p for p in _plugins]
for m in EXCLUDE:
    args += ["--exclude-module", m]
args.append(os.path.join(HERE, "LightEditor.py"))
print(" ".join('"%s"' % a if " " in a else a for a in args))
sys.exit(subprocess.call(args, cwd=HERE))
