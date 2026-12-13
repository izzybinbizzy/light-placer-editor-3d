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
FONT_FILES = ["DejaVuSans.ttf", "DejaVuSans-Bold.ttf"]
FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/TTF", "/usr/share/fonts/dejavu",
             "/usr/share/fonts/dejavu-sans-fonts", "/usr/share/fonts/truetype", "/usr/local/share/fonts",
             os.path.expanduser("~/.local/share/fonts"), os.path.expanduser("~/.fonts")]


def system_font(name):
    """A DejaVu font file installed on this system: the usual folders, then fc-match."""
    for d in FONT_DIRS:
        f = os.path.join(d, name)
        if os.path.isfile(f):
            return f
    try:
        out = subprocess.run(["fc-match", "-f", "%{file}", os.path.splitext(name)[0]],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        if os.path.basename(out) == name and os.path.isfile(out):
            return out
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def ensure_fonts():
    """The viewer's overlay text needs DejaVu Sans packed in; it is copied from the system."""
    import shutil
    os.makedirs(FONTS, exist_ok=True)
    missing = []
    for name in FONT_FILES:
        dst = os.path.join(FONTS, name)
        if os.path.isfile(dst):
            continue
        src = system_font(name)
        if src:
            shutil.copyfile(src, dst)
            print("font: %s from %s" % (name, src))
        else:
            missing.append(name)
    if missing:
        sys.exit("DejaVu Sans not found (%s). Install the DejaVu fonts package "
                 "(Debian / Ubuntu: fonts-dejavu-core, Arch: ttf-dejavu, Fedora: dejavu-sans-fonts) "
                 "and run the build again." % ", ".join(missing))


def ensure_modules():
    """Every module the program packs must be in the Python that runs this build (its venv)."""
    import importlib.util
    need = {"customtkinter": "customtkinter", "PIL": "Pillow", "numpy": "numpy", "moderngl": "moderngl",
            "lz4": "lz4", "glfw": "glfw", "PyInstaller": "pyinstaller", "tkinter": None}
    missing = [m for m in need if importlib.util.find_spec(m) is None]
    if missing:
        pip = [need[m] for m in missing if need[m]]
        msg = "Missing in %s: %s." % (sys.executable, ", ".join(missing))
        if pip:
            msg += " Run: %s -m pip install -r requirements.txt" % sys.executable
        if "tkinter" in missing:
            msg += " Tkinter is the system package (python3-tk / tk / python3-tkinter)."
        sys.exit(msg)


ensure_modules()
ensure_fonts()
args = [
    sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onefile", "--windowed", "--strip",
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
    "numpy.f2py", "numpy.matrixlib.tests",     # numpy.ma stays: np.unique / np.isin import it
    "ssl", "_ssl", "_hashlib", "http", "email", "xmlrpc",
    "unittest", "doctest", "pdb", "pydoc", "pydoc_data", "asyncio", "multiprocessing", "sqlite3",
    "unicodedata", "_zstd", "compression.zstd", "lzma", "_lzma", "bz2", "_bz2",
    "xml", "pyexpat", "_elementtree",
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
