import os
import pytest
import uproot
from coffea.nanoevents import NanoEventsFactory, TreeMakerSchema
import awkward as ak


@pytest.fixture(scope="module")
def events():
    path = os.path.abspath("tests/samples/treemaker.root")
    factory = NanoEventsFactory.from_root(
        path, treepath="PreSelection", schemaclass=TreeMakerSchema
    )
    return factory.events()


def test_listify(events):
    assert ak.to_list(events[0])


def test_uproot_write(tmp_path):
    path = os.path.abspath("tests/samples/treemaker.root")
    orig_events = NanoEventsFactory.from_root(
        path, treepath="PreSelection", schemaclass=TreeMakerSchema
    ).events()

    out_path = str(tmp_path / "treemaker_write_test.root")
    with uproot.recreate(out_path) as f:
        f["PreSelection"] = TreeMakerSchema.uproot_writeable(orig_events)

    test_events = NanoEventsFactory.from_root(
        out_path, treepath="PreSelection", schemaclass=TreeMakerSchema
    ).events()

    # Checking event structure
    assert len(orig_events) == len(test_events)
    assert ak.all(orig_events.HT == test_events.HT)
    # Checking composite structure and their behavior
    assert ak.all(orig_events.Jets.pt == test_events.Jets.pt)
    assert ak.all(orig_events.JetsAK8.x == test_events.JetsAK8.x)
    # Checking nested composite structure and their behavior
    assert ak.all(orig_events.Tracks.hitPattern == test_events.Tracks.hitPattern)
    assert ak.all(orig_events.JetsAK8.subjets.pt == test_events.JetsAK8.subjets.pt)
    assert ak.all(orig_events.JetsAK8.subjets.x == test_events.JetsAK8.subjets.x)


@pytest.mark.parametrize(
    "collection",
    ["HT", "MET", "Weight"],
)
def test_collection_exists(events, collection):
    assert hasattr(events, collection)


@pytest.mark.parametrize(
    "collection,arr_type",
    [
        ("Muons", "PtEtaPhiELorentzVector"),
        (
            "Electrons",
            "PtEtaPhiELorentzVector",
        ),
        ("Photons", "PtEtaPhiELorentzVector"),
        ("Jets", "PtEtaPhiELorentzVector"),
        ("JetsAK8", "PtEtaPhiELorentzVector"),
        ("Tracks", "LorentzVector"),
        ("GenParticles", "PtEtaPhiELorentzVector"),
        ("PrimaryVertices", "ThreeVector"),
    ],
)
def test_lorentzvector_behavior(collection, arr_type, events):
    assert ak.type(events[collection])
    assert ak.type(events[collection]).type.type.__str__().startswith(arr_type)


@pytest.mark.parametrize(
    "collection,subcollection,arr_type,element",
    [
        ("JetsAK8", "subjets", "PtEtaPhiELorentzVector", "pt"),
        ("Tracks", "hitPattern", "int32", None),
    ],
)
def test_nested_collection(collection, subcollection, arr_type, element, events):
    assert ak.type(events[collection][subcollection])
    assert ak.type(events[collection][subcollection + "Counts"])
    assert (
        ak.type(events[collection][subcollection])
        .type.type.type.__str__()
        .startswith(arr_type)
    )
    if element is None:
        assert ak.all(
            events[collection][subcollection + "Counts"]
            == ak.count(events[collection][subcollection], axis=-1)
        )
    else:
        assert ak.all(
            events[collection][subcollection + "Counts"]
            == ak.count(events[collection][subcollection][element], axis=-1)
        )


@pytest.mark.parametrize(
    "collection",
    ["JetsJECup", "JetsJECdown"],
)
def test_subbranch_field_names_not_truncated(events, collection):
    # Regression test for scikit-hep/coffea#1578: the schema previously used
    # ``k[len(cname) + 1]`` (single index) instead of a slice, truncating
    # subbranch field names to a single character. That silently collapsed
    # distinct subbranches sharing a first letter (e.g. "jerFactor" and
    # "origIndex" -> "j" and "o"), dropping one of them.
    fields = events[collection].fields
    assert "jerFactor" in fields
    assert "origIndex" in fields
    assert "j" not in fields
    assert "o" not in fields
    # Values must remain readable through the full field names.
    assert ak.all(ak.num(events[collection].jerFactor, axis=1) >= 0)
    assert ak.all(ak.num(events[collection].origIndex, axis=1) >= 0)
