"""Span-based Linearization Constituent Parser (ACL 2020).

A modern re-implementation of the original `span-linearization-parser`
codebase. The package is organised as:

* ``span_parser.data``      — treebank loading, vocabularies, embeddings.
* ``span_parser.model``     — neural modules and the ``ChartParser``.
* ``span_parser.evaluation``— the EVALB wrapper.
* ``span_parser.cli``       — the ``train`` / ``test`` / ``parse`` entry point.
"""

from .config import HParams

__all__ = ["HParams"]
