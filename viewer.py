"""Light Placer 3D Viewer - run on its own, or started by the Light Placer Editor."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lightview.app import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
