import os
import os.path as osp
import time

import pytest

from coffea import processor
from coffea.nanoevents import schemas
from coffea.processor.test_items import NanoEventsProcessor
from coffea.util import _exception_chain

ray = pytest.importorskip("ray")

_fileset = {
    "ZJets": {"files": {osp.abspath("tests/samples/nano_dy.root"): "Events"}},
    "Data": {"files": {osp.abspath("tests/samples/nano_dimuon.root"): "Events"}},
}


@pytest.fixture(scope="module")
def ray_cluster():
    # the workers don't have pytest's sys.path, and need to import this module
    env = {"PYTHONPATH": osp.dirname(__file__)}
    ray.init(num_cpus=2, include_dashboard=False, runtime_env={"env_vars": env})
    yield
    ray.shutdown()


def _count(item):
    return {"n": 1, "items": {item}}


def test_starts_local_instance(monkeypatch):
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    assert not ray.is_initialized()
    try:
        out, e = processor.RayExecutor(status=False)([1, 2], lambda i: {i}, None)
        assert ray.is_initialized()
        assert (out, e) == ({1, 2}, 0)
    finally:
        ray.shutdown()


@pytest.mark.parametrize("compression", [None, 1])
def test_runner(ray_cluster, compression):
    executor = processor.RayExecutor(
        compression=compression, treereduction=2, remote_options={"num_cpus": 1}
    )
    run = processor.Runner(
        executor=executor, schema=schemas.NanoAODSchema, chunksize=10, savemetrics=True
    )
    out, metrics = run(_fileset, processor_instance=NanoEventsProcessor(mode="virtual"))
    assert out["cutflow"]["ZJets_pt"] == 18
    assert out["cutflow"]["ZJets_mass"] == 6
    assert out["cutflow"]["Data_pt"] == 84
    assert out["cutflow"]["Data_mass"] == 66
    assert metrics["entries"] == 80


@pytest.mark.parametrize("nitems", [1, 2, 3, 4, 10])
def test_tree_reduction(ray_cluster, nitems):
    executor = processor.RayExecutor(status=False, treereduction=3)
    out, e = executor(range(nitems), _count, {"n": 100, "items": set()})
    assert (out, e) == ({"n": 100 + nitems, "items": set(range(nitems))}, 0)


def test_treereduction_too_small():
    with pytest.raises(ValueError, match="at least 2"):
        processor.RayExecutor(treereduction=1)


def test_skipped_items(ray_cluster):
    executor = processor.RayExecutor(status=False, treereduction=2)
    out, _ = executor(range(5), lambda i: _count(i) if i == 3 else None, None)
    assert out == {"n": 1, "items": {3}}
    assert executor(range(5), lambda i: None, None) == (None, 0)


def test_failure_raised_early_and_cancels(ray_cluster, tmp_path):
    def fail_first(item):
        if item == 0:
            try:
                raise FileNotFoundError("gone")
            except FileNotFoundError as e:
                raise KeyError("first item") from e
        time.sleep(0.5)
        (tmp_path / str(item)).touch()

    with pytest.raises(KeyError, match="first item") as excinfo:
        processor.RayExecutor(status=False)(range(40), fail_first, None)
    # the original exception, with its cause and then the remote traceback
    chain = _exception_chain(excinfo.value)
    assert type(chain[0]) is KeyError
    assert type(chain[1]) is FileNotFoundError
    assert isinstance(chain[2], ray.exceptions.RayTaskError)

    time.sleep(1)
    nrun = len(list(tmp_path.iterdir()))
    time.sleep(1)
    assert len(list(tmp_path.iterdir())) == nrun < 39


def test_dead_worker_names_item(ray_cluster):
    executor = processor.RayExecutor(status=False, retries=0)
    with pytest.raises(RuntimeError, match="Work item 1 caused a WorkerCrashedError"):
        executor(range(3), lambda i: os._exit(1) if i == 1 else _count(i), None)


def test_recoverable(ray_cluster):
    def fail_later(item):
        if item == 3:
            time.sleep(2)
            raise ValueError("item 3")
        if item > 3:
            # Ray interrupts a cancelled task between bytecodes, not in one long sleep
            for _ in range(600):
                time.sleep(0.1)
        return _count(item)

    executor = processor.RayExecutor(status=False, recoverable=True, treereduction=2)
    out, e = executor(range(10), fail_later, None)
    assert out == {"n": 3, "items": {0, 1, 2}}
    assert type(e) is ValueError


def _missing_file(events):
    if events.metadata["entrystart"] == 0:
        raise FileNotFoundError("gone")
    return {"nevents": len(events)}


def test_runner_error_handling(ray_cluster):
    fileset = {"ZJets": _fileset["ZJets"]}
    kwargs = {"schema": schemas.NanoAODSchema, "chunksize": 10, "skipbadfiles": True}

    run = processor.Runner(processor.RayExecutor(status=False, retries=1), **kwargs)
    assert run(fileset, processor_instance=_missing_file) == {"nevents": 30}

    # the FileNotFoundError is the cause of what the Runner raises on the worker
    run = processor.Runner(
        processor.RayExecutor(status=False, retries=0), use_result_type=True, **kwargs
    )
    out = run(fileset, processor_instance=_missing_file)
    assert out.is_err()
    assert "Failed processing file" in str(out.exception)
