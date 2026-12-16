"""Why the import stopped: the one error type of the importer."""

from __future__ import annotations


class ImportUnsupported(ValueError):
    """The authors' model holds something the importer cannot write as card nodes."""
