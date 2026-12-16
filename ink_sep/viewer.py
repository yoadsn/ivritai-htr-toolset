"""Backwards-compatible entry point for the unified development workbench."""
import sys

if __name__ == "__main__":
    from workbench.viewer import main

    main()
else:
    from workbench import viewer as _viewer

    sys.modules[__name__] = _viewer
