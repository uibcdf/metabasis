"""Opt-in recording of the transition network reference in Ackredit."""

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from depdigest import dep_digest
from smonitor.integrations import emit_from_catalog

_enabled = ContextVar("metabasis_attribution", default=False)


@dep_digest("ackredit")
@contextmanager
def attribution():
    """Credit completed network constructions in the active Ackredit session."""
    token = _enabled.set(True)
    try:
        yield
    finally:
        _enabled.reset(token)


def record_network():
    if not _enabled.get():
        return

    try:
        import ackredit

        doi = "10.1371/journal.pcbi.1000415"
        ackredit.register_item(
            id=f"doi:{doi}",
            type="article",
            title="Exploring the Free Energy Landscape: From Dynamics to Networks and Back",
            authors=[
                "Prada-Gracia, Diego",
                "Gómez-Gardeñes, Jesús",
                "Echenique, Pablo",
                "Falo, Fernando",
            ],
            year=2009,
            doi=doi,
        )
        ackredit.track_item(f"doi:{doi}", used_by="metabasis.TransitionNetwork")
    except Exception as exc:
        # An attribution provider failure must preserve the computed network.
        emit_from_catalog(
            {"code": "MTB-W001", "level": "WARNING", "source": "metabasis.attribution"},
            package_root=Path(__file__).resolve().parent,
            extra={"reason": type(exc).__name__},
        )
