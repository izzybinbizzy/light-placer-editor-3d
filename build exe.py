"""Builds the one-file Windows program: the Light Placer Editor with its 3D viewer.

Run with this folder's venv: venv\\Scripts\\python.exe "build exe.py"
Output: dist\\Light Placer Editor 3D.exe (the viewer is the same program started
with --lightview, so one file carries both).
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
args = [
    sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onefile", "--windowed",
    "--name", "Light Placer Editor 3D",
    "--distpath", os.path.join(HERE, "dist"),
    "--workpath", os.path.join(HERE, "build"),
    "--specpath", os.path.join(HERE, "build"),
    "--paths", HERE,
    "--collect-data", "customtkinter",
    "--collect-submodules", "glcontext",
    "--hidden-import", "lightview.app",
    "--hidden-import", "lightview.link",
]
# Left out to keep the program small (none is imported by the editor or the viewer -
# checked with python -X importtime; tests\ runs the packed program after a build):
# image formats Skyrim never uses, colour management, numpy's random / fft / polynomial /
# test packages, the internet stack (ssl and OpenSSL's libcrypto / libssl, http, email)
# and Python's developer tools.
EXCLUDE = [
    "matplotlib", "scipy", "glfw",     # the window is lightview\win32window.py
    "PIL._avif", "PIL.AvifImagePlugin", "PIL._webp", "PIL.WebPImagePlugin",
    "PIL._imagingcms", "PIL.ImageCms", "PIL.ImageQt",
    "numpy.random", "numpy.fft", "numpy.polynomial", "numpy.testing", "numpy.typing",
    "numpy.f2py", "numpy.matrixlib.tests",     # numpy.ma stays: np.unique / np.isin import it
    "ssl", "_ssl", "_hashlib", "http", "email", "xmlrpc",
    "unittest", "doctest", "pdb", "pydoc", "pydoc_data", "asyncio", "multiprocessing", "sqlite3",
    # compressors shutil only offers if present, decimal, XML, unicode tables, numpy's tests
    "unicodedata", "_zstd", "compression.zstd", "lzma", "_lzma", "bz2", "_bz2",
    "decimal", "_decimal", "_pydecimal", "xml", "pyexpat", "_elementtree",
    "numpy._core._multiarray_tests",
    # Pillow's other picture formats (the viewer reads DDS, the screenshot writes PNG)
    "PIL.PdfParser", "PIL.ImageShow", "PIL.ImageDraw2",     # (PIL.Image itself needs TiffTags)
    # Pillow's FreeType text (the overlay text is drawn by Windows: lightview\hud.py)
    "PIL.ImageFont", "PIL._imagingft", "PIL.ImageText",
]
# every Pillow format plugin but DDS and PNG
import PIL
_plugins = [f[:-3] for f in os.listdir(os.path.dirname(PIL.__file__))
            if f.endswith("ImagePlugin.py") and f[:-3] not in ("DdsImagePlugin", "PngImagePlugin")]
EXCLUDE += ["PIL." + p for p in _plugins]
for m in EXCLUDE:
    args += ["--exclude-module", m]
args.append(os.path.join(HERE, "LightEditor.py"))
print(" ".join('"%s"' % a if " " in a else a for a in args))
sys.exit(subprocess.call(args, cwd=HERE))
