"""Compatibility alias for :mod:`document_synth.math_render`."""
import sys

from document_synth import math_render as _math_render

sys.modules[__name__] = _math_render
