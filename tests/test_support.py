import pytest

import metabasis as mtb


def test_dependencies():
    libraries = mtb.dependency_info(format="dict")["dependencies"]
    by_name = {lib["library"]: lib["type"] for lib in libraries}
    for lib in ("ackredit", "h5py", "hdf5plugin"):
        assert by_name[lib] == "soft"
    for lib in ("argdigest", "depdigest", "pyunitwizard", "smonitor", "numpy"):
        assert by_name[lib] == "hard"


def test_suite_dependencies_advertise_only_the_uibcdf_channel():
    dependencies = mtb.dependency_info(format="dict")["dependencies"]
    routes = {entry["library"]: entry["install"] for entry in dependencies}
    for name in ("argdigest", "depdigest", "pyunitwizard", "smonitor", "ackredit"):
        assert routes[name] == {
            "conda": f"conda install -c uibcdf {name}",
            "pypi": None,
        }
    assert routes["numpy"]["pypi"] == "pip install numpy"


def test_optional_attribution():
    ackredit = pytest.importorskip("ackredit")
    with ackredit.session():
        mtb.TransitionNetwork([0, 1])
        assert not ackredit.get_used_items()
        with mtb.attribution():
            mtb.TransitionNetwork([0, 1])
        assert "doi:10.1371/journal.pcbi.1000415" in ackredit.get_used_items()
