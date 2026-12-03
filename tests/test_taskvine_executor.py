import sys
import signal
import os.path as osp
import pytest
from coffea import processor


try:
    import ndcctools.taskvine as vine
except ModuleNotFoundError:
    pytest.skip("could not import taskvine!", allow_module_level=True)

if sys.platform.startswith("win"):
    pytest.skip("skipping tests that only function in linux", allow_module_level=True)


def test_taskvine_executor_nanoevents_analysis():
    from coffea.processor.test_items import NanoEventsProcessor

    filelist = {
        "ZJets": {
            "treename": "Events",
            "files": [osp.abspath("tests/samples/nano_dy.root")],
            "metadata": {"checkusermeta": True, "someusermeta": "hello"},
        },
        "Data": {
            "treename": "Events",
            "files": [osp.abspath("tests/samples/nano_dimuon.root")],
            "metadata": {"checkusermeta": True, "someusermeta2": "world"},
        },
    }

    port = 9123
    executor = processor.TaskVineExecutor(port=port)

    run = processor.Runner(
        executor=executor,
        skipbadfiles=True,
        schema=processor.NanoAODSchema,
        maxchunks=10000,
        chunksize=1000,
    )

    workers = vine.Factory(
        batch_type="local",
        manager_host_port=f"localhost:{port}",
        log_file="factory.log",
    )
    workers.max_workers = 1
    workers.min_workers = 1
    workers.timeout = 600
    workers.cores = 1
    workers.memory = 500
    workers.disk = 1000
    workers.debug = "all"
    workers.debug_file = "factory.log"

    with workers:
        hists = run(filelist, "Events", processor_instance=NanoEventsProcessor())

    assert hists["cutflow"]["ZJets_pt"] == 18
    assert hists["cutflow"]["ZJets_mass"] == 6
    assert hists["cutflow"]["Data_pt"] == 84
    assert hists["cutflow"]["Data_mass"] == 66


def test_handle_early_terminate_soft_then_hard(monkeypatch):
    from coffea.processor import taskvine_executor as tv

    cancelled = []

    class FakeManager:
        class console:
            @staticmethod
            def printf(*args, **kwargs):
                pass

        @staticmethod
        def cancel_by_category(category):
            cancelled.append(category)

    monkeypatch.setattr(tv, "manager", FakeManager)
    monkeypatch.setattr(tv, "early_terminate", False)

    # first interrupt: soft-terminate the run, no exception, results preserved
    tv._handle_early_terminate(signal.SIGINT, None)
    assert tv.early_terminate is True
    assert cancelled == ["processing", "accumulating"]

    # second interrupt: hard-terminate
    with pytest.raises(KeyboardInterrupt):
        tv._handle_early_terminate(signal.SIGINT, None)


def test_run_resets_early_terminate(monkeypatch):
    from coffea.processor import taskvine_executor as tv

    class FakeManager:
        executor = None

        def _processing(self, items, function, accumulator):
            assert tv.early_terminate is False
            return accumulator

    class FakeExecutor:
        custom_init = None
        desc = "Processing"

    # a soft termination in an earlier phase or run must not stop this one
    monkeypatch.setattr(tv, "vine", True)
    monkeypatch.setattr(tv, "manager", FakeManager())
    monkeypatch.setattr(tv, "early_terminate", True)
    assert tv.run(FakeExecutor(), [], None, {"n": 1}) == {"n": 1}
