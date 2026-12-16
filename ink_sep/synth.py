"""Compatibility alias for the generator moved to :mod:`document_synth.synth`.

Keep the same module object so legacy monkey-patching of generator internals
continues to affect the canonical implementation.
"""
import sys

from document_synth import synth as _synth

sys.modules[__name__] = _synth
