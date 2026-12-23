"""Sparse transition networks from discrete trajectories."""

from pathlib import Path

from depdigest import get_info as _get_info
from smonitor.integrations import ensure_configured as _ensure_configured

_ensure_configured(Path(__file__).resolve().parent)

from . import io  # noqa: E402
from ._ackredit import attribution  # noqa: E402
from ._private.arguments import ArgumentError  # noqa: E402
from .network import TransitionNetwork  # noqa: E402


def dependency_info(format: str = "table"):
    """Report the availability of required and optional dependencies."""
    return _get_info("metabasis", format=format)


__all__ = ["io", "ArgumentError", "TransitionNetwork", "attribution", "dependency_info"]
