import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from uavguard.data import list_recordings, DOI, URL
from uavguard.pipeline import build_table, run_audit


def test_zenodo_dataset_present():
    recs = list_recordings()
    assert len(recs) >= 11
    assert DOI.startswith("10.5281/zenodo")
    assert "zenodo.org" in URL


def test_features_and_audit_smoke():
    tab = build_table()
    assert tab["X"].shape[0] > 50
    assert set(tab["y_det"]) == {0, 1}
    # tiny smoke: only detection random fold via build
    assert tab["n_recordings"] >= 11
