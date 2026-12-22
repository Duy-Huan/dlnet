"""Shared types of `dlnet.vendor`: the error and the problem record `check` returns."""

from __future__ import annotations

from dataclasses import dataclass


class VendorError(ValueError):
    """A vendoring request cannot be honoured (the reason is the message)."""


@dataclass(frozen=True)
class Problem:
    """One finding of `vendor.check`: `severity` is "error" or "warning"."""

    code: str
    severity: str
    message: str
    path: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "path": self.path,
        }

    def __str__(self) -> str:
        where = f" {self.path}:" if self.path else ""
        return f"{self.severity} {self.code}{where} {self.message}"
