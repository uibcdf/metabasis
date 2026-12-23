"""Shared primitives for h5mtb 1.0. Import HDF5 only at the file boundary."""

import contextlib
import math
import os
import sqlite3
import tempfile
import warnings
from functools import lru_cache
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import pyunitwizard as puw
from depdigest import dep_digest
from smonitor.integrations.diagnostic import CatalogException

from .._private.arguments import COMPRESSIONS, RELATIONS, boolean, digest_dt, option
from .._private.queries import BLOCK as BLOCK
from .._private.queries import block_size as block_size
from .._private.queries import ranges as ranges

PAGE = 1024
MAP = "mappings/state_to_node"
WIDTHS = {
    "compact": ("<u4", "<u4"),
    "standard": ("<u4", "<u8"),
    "large": ("<u8", "<u8"),
}


class FormatError(CatalogException, ValueError):
    """An h5mtb schema or consistency check failed."""


def fail(obj, reason):
    raise FormatError(
        code="MTB-E002",
        extra={"location": f"{obj.file.filename} {obj.name}", "reason": reason},
    )


@lru_cache(maxsize=1)
@dep_digest("h5py")
def backend():
    import h5py

    return h5py


def available_filter(code, write=False):
    z = backend().h5z
    if not z.filter_avail(code) and code in (32015, 32026):
        try:
            import hdf5plugin  # noqa: F401
        except ImportError:
            pass
    required = 3 if write else 2
    return z.filter_avail(code) and z.get_filter_info(code) & required == required


class Layout:
    def __init__(self, compression, checksum):
        self.checksum = boolean(checksum, "checksum")
        option(compression, "compression", COMPRESSIONS)
        if compression == "auto":
            compression = "zstd" if available_filter(32015, True) else "gzip"
            if compression == "gzip":
                warnings.warn(
                    "Zstandard unavailable, using portable gzip for h5mtb.",
                    UserWarning,
                    stacklevel=3,
                )
        if compression in ("none", "raw"):
            compression = None
        code = {"zstd": 32015, "blosc2-lz4": 32026, "lzf": 32000, "gzip": 1}.get(
            compression
        )
        if code and not available_filter(code, True):
            raise ValueError(f"HDF5 filter {compression} ({code}) unavailable")
        self.codec = compression

    def column(self, group, name, size, dtype):
        trajectory = group.name.startswith("/trajectories")
        options = {}
        if size * np.dtype(dtype).itemsize >= 4096 and (self.codec or self.checksum):
            options.update(
                chunks=(min(size, 65536 if trajectory else 4096),),
                fletcher32=self.checksum,
            )
            if self.codec == "zstd":
                options.update(
                    compression=32015,
                    compression_opts=(3 if trajectory else 1,),
                    shuffle=True,
                )
            elif self.codec == "blosc2-lz4":
                options.update(
                    compression=32026, compression_opts=(0, 0, 0, 0, 1, 1, 1)
                )
            elif self.codec:
                options.update(compression=self.codec, shuffle=True)
                if self.codec == "gzip":
                    options["compression_opts"] = 1
        return group.create_dataset(name, shape=(size,), dtype=dtype, **options)


def time_parts(value):
    dt = digest_dt(value)
    if isinstance(dt, Real):
        return dt, "reduced"
    return puw.get_value(dt), str(puw.get_unit(dt))


def store_time(group, dt):
    value, unit = time_parts(dt)
    if isinstance(value, Integral):
        value = int(value)
        if value >= 2**64:
            raise OverflowError("dt exceeds uint64")
    else:
        if float(value) != value:
            raise ValueError("dt would lose precision in storage")
        value = float(value)
    group.attrs.update(dt_value=value, dt_unit=unit)


def read_time(group):
    value, unit = attr(group, "dt_value"), attr(group, "dt_unit")
    if not isinstance(value, Real) or not isinstance(unit, str):
        fail(group, "Invalid time value or unit")
    try:
        return digest_dt(value.item() if unit == "reduced" else f"{value} {unit}")
    except (TypeError, ValueError, OverflowError) as exc:
        fail(group, f"Invalid sampling interval ({exc})")


def compatible(a, b):
    x, u = time_parts(a)
    y, v = time_parts(b)
    if "reduced" in (u, v):
        return u == v and x == y
    return math.isclose(x, puw.get_value(b, to_unit=u), rel_tol=1e-12)


def attr(group, name):
    if name not in group.attrs:
        fail(group, f"Missing attribute {name}")
    value = group.attrs[name]
    if not np.isscalar(value):
        fail(group, f"Expected scalar attribute {name}")
    return value


def integer_attr(group, name, dtype):
    value = attr(group, name)
    if not isinstance(value, np.integer) or value.dtype != np.dtype(dtype):
        fail(group, f"Expected {dtype} attribute {name}")
    return int(value)


def child(group, name, kind):
    parts = name.split("/")
    for index, part in enumerate(parts):
        if not isinstance(group.get(part, getlink=True), backend().HardLink):
            fail(group, f"Missing or external {part}")
        item = group[part]
        if index < len(parts) - 1 and not isinstance(item, backend().Group):
            fail(group, f"Invalid group {part}")
        group = item
    if not isinstance(group, kind):
        fail(group, "Unexpected HDF5 object type")
    return group


def subgroup(group, name):
    return child(group, name, backend().Group)


def column(group, name, dtype, size=None):
    ds = child(group, name, backend().Dataset)
    if (
        ds.ndim != 1
        or ds.dtype != np.dtype(dtype)
        or (size is not None and len(ds) != size)
    ):
        fail(
            ds, f"Expected {dtype} vector of length {size if size is not None else 'N'}"
        )
    if ds.is_virtual or ds.external:
        fail(ds, "External data is not supported")
    props = ds.id.get_create_plist()
    for i in range(props.get_nfilters()):
        code = props.get_filter(i)[0]
        if not available_filter(code):
            fail(ds, f"Missing HDF5 filter {code}")
    return ds


def offsets(group, n, total):
    ds = column(group, "offsets", "<u8", n + 1)
    if int(ds[0]) != 0 or int(ds[-1]) != total:
        fail(ds, "Invalid offset endpoints")
    return ds


def bounds(ds, start, end, limit, strict=False):
    values = ds[start : end + 1]
    if (
        len(values) != end - start + 1
        or int(values[-1]) > limit
        or np.any(values[1:] < values[:-1])
        or (strict and np.any(values[1:] == values[:-1]))
    ):
        fail(ds, f"Invalid offset range at row {start}")
    return values


def header(file):
    if (
        attr(file, "format") != "h5mtb"
        or integer_attr(file, "version_major", "u2") != 1
    ):
        fail(file, "Unsupported h5mtb format or major version")
    integer_attr(file, "version_minor", "u2")
    if "required_features" in file.attrs and attr(file, "required_features") != "":
        fail(file, "Unknown required features")
    if "network" not in file and "trajectories" not in file:
        fail(file, "Empty h5mtb container")
    if MAP.split("/")[0] in file and "network" not in file:
        fail(file, "A state mapping requires a network")
    if "network" in file and "trajectories" in file:
        value = attr(file, "relation")
        if value not in RELATIONS or (value == "mapped" and "mappings" not in file):
            fail(file, "Invalid or missing relationship")
    elif "relation" in file.attrs:
        fail(file, "Relationship requires both data groups")


@contextlib.contextmanager
def scratch(directory=None):
    """Use a private disk-backed index, with a bounded SQLite page cache."""
    with tempfile.TemporaryDirectory(dir=directory) as work:
        db = sqlite3.connect(Path(work) / "sort.db")
        try:
            db.execute("PRAGMA temp_store=FILE")
            db.execute("PRAGMA cache_size=-4096")
            db.execute("PRAGMA journal_mode=OFF")
            yield db
        finally:
            db.close()


@contextlib.contextmanager
def publish(path, overwrite):
    """Sync a private sibling file and make the finished file visible atomically."""
    from ._validation import basic

    dest = Path(path)
    if not boolean(overwrite, "overwrite") and os.path.lexists(dest):
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".h5mtb-") as work:
        tmp = Path(work) / "snapshot"
        with backend().File(tmp, "w", libver="v110", rdcc_nbytes=1024**2) as file:
            file.attrs.update(
                format="h5mtb", version_major=np.uint16(1), version_minor=np.uint16(0)
            )
            yield file, work
            file.flush()
        with backend().File(tmp, "r") as file:
            basic(file, "all")
            if overwrite and dest.is_file() and backend().is_hdf5(dest):
                with backend().File(dest, "r") as old:
                    dropped = set(old) - set(file)
                    if dropped:
                        warnings.warn(
                            f"Replacing {dest} drops groups {sorted(dropped)}",
                            UserWarning,
                            stacklevel=3,
                        )
        with tmp.open("rb") as handle:
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(tmp, dest)
        else:
            os.link(tmp, dest)
        if hasattr(os, "O_DIRECTORY"):
            try:
                fd = os.open(dest.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            except OSError as exc:
                raise OSError(f"Published {dest}, but directory sync failed") from exc
