"""PyInstaller standalone entrypoint for wtm视频工作站v1."""

import multiprocessing
import os
import sys


def _main() -> int:
    os.environ.setdefault("SAM2_BUILD_CUDA", "0")
    from vfx_tracker.main import main

    return main()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(_main())
