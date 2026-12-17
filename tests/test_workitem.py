#!/usr/bin/env python3

import json
import os.path as osp
import uuid

from coffea import processor
from coffea.nanoevents import schemas
from coffea.processor.executor import WorkItem
from coffea.processor.test_items import NanoEventsProcessor


def test_work_item():
    item1 = WorkItem("TestDataSet", "/a/b/c.root", "Events", 500, 670, "abc", {})
    item2 = WorkItem(
        "TestDataSet", "/a/b/c.root", "Events", 500, 670, "abc", {"meta": "data"}
    )
    item3 = WorkItem("TestDataSet", "/a/b/c.root", "Events", 500, 760, "abc", {})

    assert item1 == item1
    assert item1 == item2
    assert item1 != item3
    assert item1.dataset == "TestDataSet"
    assert item1.filename == "/a/b/c.root"
    assert item1.treename == "Events"
    assert item1.entrystart == 500
    assert item1.entrystop == 670
    assert item1.fileuuid == "abc"
    assert len(item1) == 670 - 500
    assert len(item3) == 760 - 500

    # Test if hashable
    hash(item2)

    # Test if usermeta is mutable
    item1.usermeta["user"] = "meta"


def test_work_item_dict_round_trip():
    item = WorkItem(
        "TestDataSet",
        "/a/b/c.root",
        "Events",
        500,
        670,
        uuid.uuid4().bytes,
        {"xs": 1.5},
        frozenset({"Muon_pt", "Jet_pt"}),
    )
    data = json.loads(json.dumps(item.to_dict()))
    assert data["preload"] == ["Jet_pt", "Muon_pt"]

    back = WorkItem.from_dict(data)
    assert back == item
    assert back.fileuuid == item.fileuuid
    assert back.usermeta == item.usermeta
    assert back.preload == item.preload

    bare = WorkItem("TestDataSet", "/a/b/c.root", "Events", 0, 10, b"")
    assert WorkItem.from_dict(json.loads(json.dumps(bare.to_dict()))) == bare


def test_preprocessed_work_items_run_after_json_round_trip():
    fileset = {
        "ZJets": {
            "files": {osp.abspath("tests/samples/nano_dy.root"): "Events"},
            "metadata": {"checkusermeta": True, "someusermeta": "hello"},
        }
    }
    run = processor.Runner(
        executor=processor.IterativeExecutor(),
        schema=schemas.NanoAODSchema,
        chunksize=15,
    )
    items = list(run.preprocess(fileset))
    loaded = [
        WorkItem.from_dict(d)
        for d in json.loads(json.dumps([i.to_dict() for i in items]))
    ]
    assert loaded == items
    assert [i.fileuuid for i in loaded] == [i.fileuuid for i in items]

    out = run(loaded, processor_instance=NanoEventsProcessor(mode="virtual"))
    assert out["cutflow"]["ZJets_pt"] == 18
    assert out["cutflow"]["ZJets_mass"] == 6
