"""Input contracts for discrete trajectories and their common sampling interval."""

from collections.abc import Sequence
from math import isfinite
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import pyunitwizard as puw
from smonitor.integrations.diagnostic import CatalogException

# Distinguish an empty constructor from explicitly supplied invalid input.
NO_TRAJECTORIES = object()
RELATIONS = ("independent", "identity", "mapped")
COMPRESSIONS = (None, "auto", "gzip", "lzf", "zstd", "blosc2-lz4", "raw", "none")


class ArgumentError(CatalogException, ValueError):
    """Invalid input to a Metabasis operation."""


def _invalid(argument, requirement):
    raise ArgumentError(
        code="MTB-E001", extra={"argument": argument, "requirement": requirement}
    )


def _count_or_id(value, name, maximum):
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not 0 <= int(value) <= maximum
    ):
        _invalid(name, f"an integer between 0 and {maximum}")
    return int(value)


def _sequence(value):
    return isinstance(value, (Sequence, np.ndarray)) and not isinstance(
        value, (str, bytes, bytearray)
    )


def digest_label(value):
    if not isinstance(value, str) or not value.strip():
        _invalid("label", "a nonblank string")
    return value


def digest_storage(value):
    if not isinstance(value, str) or value not in ("compact", "standard", "large"):
        _invalid("storage", "one of 'compact', 'standard' or 'large'")
    return value


def node_reference(value, name):
    if type(value) is int and 0 <= value < 2**63:
        return value
    if isinstance(value, str):
        return digest_label(value)
    return _count_or_id(value, name, 2**63 - 1)


def node_ids(value, name="nodes"):
    """Validate public IDs and labels, preserving the numeric array path."""
    if not _sequence(value):
        _invalid(name, "a sequence of node IDs")
    if isinstance(value, np.ndarray):
        if value.ndim != 1 or np.ma.isMaskedArray(value):
            _invalid(name, "a one-dimensional array of node IDs or labels")
        if value.dtype.kind in "iu":
            if value.size and (value.min() < 0 or int(value.max()) > 2**63 - 1):
                _invalid(name, "nonnegative signed 64-bit IDs")
            return np.require(value, dtype=np.int64, requirements=["A"])
        if value.dtype.kind not in "UO":
            _invalid(name, "node IDs or labels")
        value = value.tolist()
    for item in value:
        if type(item) is not int or not 0 <= item < 2**63:
            node_reference(item, name)
    return value


def edge_pairs(sources, targets):
    sources = node_ids(sources, "sources")
    targets = node_ids(targets, "targets")
    if len(sources) != len(targets):
        _invalid("targets", "as many targets as sources")
    return sources, targets


def digest_nodes(nodes, allow_groups=False, new_id=None, new_ids=None):
    """Normalize grouping inputs to a batch while keeping other selections flat."""
    if not allow_groups:
        return node_ids(nodes)
    if not _sequence(nodes) or (
        isinstance(nodes, np.ndarray)
        and (nodes.ndim not in (1, 2) or np.ma.isMaskedArray(nodes))
    ):
        _invalid("nodes", "a sequence of nodes or a sequence of node groups")
    if not len(nodes) or _sequence(nodes[0]):
        if new_id is not None:
            _invalid("new_id", "a flat node sequence (use new_ids for a batch)")
        return [node_ids(group) for group in nodes]
    if new_ids is not None:
        _invalid("new_ids", "a sequence of groups (use new_id for a single group)")
    return [node_ids(nodes)]


def boolean(value, name):
    if not isinstance(value, (bool, np.bool_)):
        _invalid(name, "a boolean")
    return bool(value)


def project_input(block):
    """Encode a flat selection with the same gap and label rules as trajectory input."""
    if _sequence(block) and getattr(block, "ndim", 1) == 1 and not len(block):
        return np.empty(0, dtype=np.int64), []
    array, names = digest_trajectory(block)
    return np.asarray(array[0], dtype=np.int64), names


def _encode_states(row, name, labels):
    # Temporary codes start at -2 so explicit IDs and the gap marker remain
    # unambiguous. Only distinct strings cross the Python/Rust boundary.
    for value in row:
        if isinstance(value, str):
            code = labels.get(value)
            if code is None:
                if not value.strip():
                    _invalid(name, "nonblank state labels")
                code = labels[value] = -2 - len(labels)
            yield code
        elif (
            isinstance(value, Integral)
            and not isinstance(value, bool)
            and -1 <= int(value) < 2**63
        ):
            yield int(value)
        else:
            _invalid(name, "nonnegative integer IDs, nonblank labels or -1 for gaps")


def _numeric_block(value, name):
    """Validate once and keep a matrix as one native input, including strided views."""
    if np.ma.isMaskedArray(value) or not value.size:
        _invalid(name, "a nonempty unmasked integer array")
    if value.dtype.kind == "i" and value.min() < -1:
        _invalid(name, "nonnegative state IDs or -1 for a gap")
    if value.dtype.kind == "u" and value.itemsize == 8:
        if int(value.max()) > np.iinfo(np.int64).max:
            _invalid(name, "state IDs within the signed 64-bit range")
        # All validated uint64 IDs have a clear sign bit.
        value = np.require(value, dtype=np.uint64, requirements=["A", "E"]).view(
            np.int64
        )
    if value.itemsize <= 4:
        dtype = np.uint32 if value.dtype.kind == "u" else np.int32
    else:
        dtype = np.int64
    block = np.require(value, dtype=dtype, requirements=["A", "E"])
    return block[None, :] if block.ndim == 1 else block


def _states(row, name, labels):
    if (
        not _sequence(row)
        or (isinstance(row, np.ndarray) and row.ndim != 1)
        or not len(row)
    ):
        _invalid(name, "a nonempty one-dimensional sequence of IDs or labels")
    if isinstance(row, np.ndarray):
        if row.dtype.kind not in "iuUO" or np.ma.isMaskedArray(row):
            _invalid(name, "an array of integer IDs or string labels")
        if row.dtype.kind in "iu":
            return _numeric_block(row, name)
    # Exact Python ints bypass the Integral ABC check. Validate other values
    # before NumPy can silently turn mixed booleans into integer IDs.
    if isinstance(row, np.ndarray) or any(
        type(x) is not int and (isinstance(x, bool) or not isinstance(x, Integral))
        for x in row
    ):
        states = np.fromiter(_encode_states(row, name, labels), np.int64, len(row))
        return states[None, :]
    try:
        states = np.asarray(row, dtype=np.int64)
    except OverflowError:
        _invalid(name, "state IDs within the signed 64-bit range")
    if states.min() < -1:
        _invalid(name, "nonnegative state IDs or -1 for a gap")
    return states[None, :]


def digest_trajectories(trajectories, archive=False):
    value = trajectories
    if archive:
        # A writer validates each block as it arrives. Never exhaust a one-shot iterator here.
        if value is not None and (
            isinstance(value, (str, bytes)) or not hasattr(value, "__iter__")
        ):
            _invalid("trajectories", "sequences or a trajectory block stream")
        return value
    if value is NO_TRAJECTORIES:
        return [], []
    if isinstance(value, np.ndarray) and value.ndim not in (1, 2):
        _invalid("trajectories", "a one- or two-dimensional array")
    if not _sequence(value) or not len(value):
        _invalid("trajectories", "at least one discrete trajectory")
    if isinstance(value, np.ndarray) and value.dtype.kind in "iu":
        return [_numeric_block(value, "trajectories")], []
    rows = value if _sequence(value[0]) else (value,)
    labels = {}
    arrays = [_states(row, f"trajectories[{i}]", labels) for i, row in enumerate(rows)]
    return arrays, list(labels)


def digest_trajectory(value):
    labels = {}
    states = _states(value, "trajectory", labels)
    return states, list(labels)


def digest_dt(value):
    requirement = "a finite positive scalar in reduced units or a time quantity"
    if isinstance(value, Real) and not isinstance(value, bool):
        magnitude = value
    else:
        if not puw.is_quantity(value):
            _invalid("dt", requirement)
        if not puw.configure.has_active_policy():
            if puw.configure.get_default_form() is None:
                puw.configure.set_default_form("pint")
            if puw.configure.get_default_parser() is None:
                puw.configure.set_default_parser("pint")
        try:
            if isinstance(value, str):
                value = puw.quantity(value)
            is_time = puw.check(value, dimensionality={"[T]": 1})
            magnitude = puw.get_value(value)
        except Exception as exc:
            raise ArgumentError(
                code="MTB-E001", extra={"argument": "dt", "requirement": requirement}
            ) from exc
        if not is_time or not isinstance(magnitude, Real):
            _invalid("dt", requirement)
    if not isfinite(magnitude) or magnitude <= 0:
        _invalid("dt", requirement)
    return value


def output_path(path):
    try:
        return Path(path)
    except TypeError:
        _invalid("path", "a filesystem path")


def option(value, name, choices):
    if not isinstance(value, (str, type(None))) or value not in choices:
        _invalid(name, f"one of {choices}")
    return value


ARGUMENT_DIGESTERS = {
    "i": lambda value: node_reference(value, "i"),
    "j": lambda value: node_reference(value, "j"),
    "node": lambda value: node_reference(value, "node"),
    "label": digest_label,
    "weight": lambda value: _count_or_id(value, "weight", 2**64 - 1),
    "nodes": digest_nodes,
    "new_id": lambda value: None if value is None else node_reference(value, "new_id"),
    "new_ids": lambda value: None if value is None else node_ids(value, "new_ids"),
    "in_place": lambda value: boolean(value, "in_place"),
    "track_microstates": lambda value: boolean(value, "track_microstates"),
    "trajectories": digest_trajectories,
    "trajectory": digest_trajectory,
    "dt": digest_dt,
    "storage": digest_storage,
    "path": output_path,
    "overwrite": lambda value: boolean(value, "overwrite"),
    "checksum": lambda value: boolean(value, "checksum"),
    "include_incoming": lambda value: boolean(value, "include_incoming"),
    "relation": lambda value: option(value, "relation", RELATIONS),
    "compression": lambda value: option(value, "compression", COMPRESSIONS),
}
