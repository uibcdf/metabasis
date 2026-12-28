"""Dependency declarations for DepDigest."""

LIBRARIES = {
    "numpy": {"type": "hard", "pypi": "numpy", "conda": "numpy"},
    "networkx": {"type": "soft", "pypi": "networkx", "conda": "networkx"},
    "h5py": {"type": "soft", "pypi": "h5py", "conda": "h5py"},
    "hdf5plugin": {"type": "soft", "pypi": "hdf5plugin", "conda": "hdf5plugin"},
    **{
        name: {
            "type": "soft" if name == "ackredit" else "hard",
            "pypi": None,
            "conda": name,
            "channel": "uibcdf",
        }
        for name in ("argdigest", "depdigest", "pyunitwizard", "smonitor", "ackredit")
    },
}
