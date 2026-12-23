"""The one error of the experiment API."""

from __future__ import annotations


class ExpError(RuntimeError):
    """An experiment operation was refused or failed; the message says what to do next.

    The CLI prints it with the error id `E-EXP` (`dlnet.errors.CATALOG`)."""
