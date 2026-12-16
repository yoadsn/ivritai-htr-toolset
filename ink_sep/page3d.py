"""Compatibility alias for :mod:`document_synth.page3d`."""
import sys

from document_synth import page3d as _page3d

sys.modules[__name__] = _page3d
