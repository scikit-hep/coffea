import os.path as osp

import pytest

from coffea import processor
from coffea.nanoevents import schemas
from coffea.processor.test_items import NanoEventsProcessor

ray = pytest.importorskip("ray")

_fileset = {
    "ZJets": {"files": {osp.abspath("tests/samples/nano_dy.root"): "Events"}},
    "Data": {"files": {osp.abspath("tests/samples/nano_dimuon.root"): "Events"}},
}


@pytest.fixture
def ray_shutdown():
    yield
    ray.shutdown()


@pytest.mark.parametrize("compression", [None, 1])
def test_ray_executor(ray_shutdown, compression):
    executor = processor.RayExecutor(
        status=False,
        compression=compression,
        treereduction=2,
        remote_options={"num_cpus": 1},
    )
    run = processor.Runner(
        executor=executor, schema=schemas.NanoAODSchema, chunksize=10
    )
    # Ray isn't initialized yet, so the executor starts a local instance
    out = run(_fileset, processor_instance=NanoEventsProcessor(mode="virtual"))
    assert ray.is_initialized()
    assert out["cutflow"]["ZJets_pt"] == 18
    assert out["cutflow"]["ZJets_mass"] == 6
    assert out["cutflow"]["Data_pt"] == 84
    assert out["cutflow"]["Data_mass"] == 66
