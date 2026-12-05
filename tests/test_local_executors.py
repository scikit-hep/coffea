import os.path as osp
import time

import pyarrow
import pytest
from cachetools import LRUCache

from coffea import processor
from coffea.nanoevents import schemas
from coffea.processor import Err, Ok
from coffea.processor.executor import ExecutorBase, UprootMissTreeError
from coffea.processor.test_items import NanoEventsProcessor

_exceptions = (FileNotFoundError, UprootMissTreeError, pyarrow.ArrowInvalid)


@pytest.mark.parametrize("filetype", ["ttree", "rntuple", "parquet"])
@pytest.mark.parametrize("skipbadfiles", [False, True, _exceptions])
@pytest.mark.parametrize("maxchunks", [None, 1000])
@pytest.mark.parametrize("compression", [None, 0])
@pytest.mark.parametrize(
    "executor", [processor.IterativeExecutor, processor.FuturesExecutor]
)
@pytest.mark.parametrize("mode", ["eager", "virtual"])
@pytest.mark.parametrize("processor_type", ["ProcessorABC", "Callable"])
def test_nanoevents_analysis(
    executor, compression, maxchunks, skipbadfiles, filetype, mode, processor_type
):
    if processor_type == "Callable":
        processor_instance = NanoEventsProcessor(mode=mode, check_filehandle=True)
    else:
        processor_instance = NanoEventsProcessor(
            mode=mode, check_filehandle=True
        ).process

    suffix = {"ttree": ".root", "rntuple": "_rntuple.root", "parquet": ".parquet"}[
        filetype
    ]
    runner_format = "parquet" if filetype == "parquet" else "root"
    # for parquet, treename-mismatch isn't a failure mode; substitute a malformed
    # parquet file so the dataset still has a non-OSError raise like root gets
    # from UprootMissTreeError
    bad_second_file = (
        "tests/samples/nano_dy_malformed.parquet"
        if filetype == "parquet"
        else f"tests/samples/nano_dy_SpecialTree{suffix}"
    )
    bad_only_file = (
        "tests/samples/nano_dy_malformed.parquet"
        if filetype == "parquet"
        else f"tests/samples/nano_dy{suffix}"
    )

    filelist = {
        "DummyBadMissingFile": {
            "treename": "Events",
            "files": [osp.abspath(f"tests/samples/non_existent{suffix}")],
        },
        "ZJetsBadMissingTree": {
            "treename": "NotEvents",
            "files": [
                osp.abspath(f"tests/samples/nano_dy{suffix}"),
                osp.abspath(bad_second_file),
            ],
        },
        "ZJetsBadMissingTreeAllFiles": {
            "treename": "NotEvents",
            "files": [osp.abspath(bad_only_file)],
        },
        "ZJets": {
            "treename": "Events",
            "files": [osp.abspath(f"tests/samples/nano_dy{suffix}")],
            "metadata": {"checkusermeta": True, "someusermeta": "hello"},
        },
        "Data": {
            "treename": "Events",
            "files": [osp.abspath(f"tests/samples/nano_dimuon{suffix}")],
            "metadata": {"checkusermeta": True, "someusermeta2": "world"},
        },
    }

    executor = executor(compression=compression)
    run = processor.Runner(
        executor=executor,
        skipbadfiles=skipbadfiles,
        schema=schemas.NanoAODSchema,
        maxchunks=maxchunks,
        format=runner_format,
    )

    if skipbadfiles == _exceptions:
        hists = run(
            filelist,
            processor_instance=processor_instance,
            treename="Events",
        )
        assert hists["cutflow"]["ZJets_pt"] == 18
        assert hists["cutflow"]["ZJets_mass"] == 6
        assert hists["cutflow"]["ZJetsBadMissingTree_pt"] == 18
        assert hists["cutflow"]["ZJetsBadMissingTree_mass"] == 6
        assert hists["cutflow"]["Data_pt"] == 84
        assert hists["cutflow"]["Data_mass"] == 66

    else:
        with pytest.raises(_exceptions):
            hists = run(
                filelist,
                processor_instance=processor_instance,
                treename="Events",
            )
        with pytest.raises(_exceptions):
            hists = run(
                filelist,
                processor_instance=processor_instance,
                treename="NotEvents",
            )


@pytest.mark.parametrize("filetype", ["ttree", "rntuple", "parquet"])
@pytest.mark.parametrize("align_clusters", [False, True])
def test_preprocessing(align_clusters, filetype):
    suffix = {"ttree": ".root", "rntuple": "_rntuple.root", "parquet": ".parquet"}[
        filetype
    ]
    runner_format = "parquet" if filetype == "parquet" else "root"
    nano_dy = f"tests/samples/nano_dy{suffix}"
    nano_dy_empty = f"tests/samples/nano_dy_empty{suffix}"

    fileset = {
        "only_empty": {
            "files": {
                nano_dy_empty: "Events",
            },
        },
        "nonempty_and_empty": {
            "files": {
                nano_dy: "Events",
                nano_dy_empty: "Events",
            },
        },
        "empty_and_nonempty": {
            "files": {
                nano_dy_empty: "Events",
                nano_dy: "Events",
            },
        },
        "only_nonempty": {
            "files": {
                nano_dy: "Events",
            },
        },
    }

    executor = processor.IterativeExecutor()
    if filetype == "parquet" and align_clusters:
        with pytest.raises(
            ValueError, match="align_clusters is only supported for ROOT"
        ):
            processor.Runner(
                executor=executor,
                schema=schemas.NanoAODSchema,
                chunksize=7,
                align_clusters=align_clusters,
                format=runner_format,
            )
        return

    run = processor.Runner(
        executor=executor,
        schema=schemas.NanoAODSchema,
        chunksize=7,
        align_clusters=align_clusters,
        format=runner_format,
    )
    chunks = list(run.preprocess(fileset))
    if align_clusters:
        assert len(chunks) == 6
        for chunk in chunks:
            if chunk.dataset == "only_empty":
                assert chunk.filename == nano_dy_empty
                assert chunk.entrystart == 0
                assert chunk.entrystop == 0
            elif (
                chunk.dataset == "nonempty_and_empty"
                or chunk.dataset == "empty_and_nonempty"
            ):
                assert chunk.filename in [nano_dy, nano_dy_empty]
                if chunk.filename == nano_dy:
                    assert chunk.entrystart == 0
                    assert chunk.entrystop == 40
                else:
                    assert chunk.entrystart == 0
                    assert chunk.entrystop == 0
            elif chunk.dataset == "only_nonempty":
                assert chunk.filename == nano_dy
                assert chunk.entrystart == 0
                assert chunk.entrystop == 40
    else:
        assert len(chunks) == 21
        for chunk in chunks:
            if chunk.dataset == "only_empty":
                assert chunk.filename == nano_dy_empty
                assert chunk.entrystart == 0
                assert chunk.entrystop == 0
            elif (
                chunk.dataset == "nonempty_and_empty"
                or chunk.dataset == "empty_and_nonempty"
            ):
                assert chunk.filename in [nano_dy, nano_dy_empty]
                if chunk.filename == nano_dy:
                    assert chunk.entrystart in [0, 7, 14, 21, 28, 35]
                    assert (
                        chunk.entrystop == chunk.entrystart + 7
                        if chunk.entrystart != 35
                        else 40
                    )
                else:
                    assert chunk.entrystart == 0
                    assert chunk.entrystop == 0
            elif chunk.dataset == "only_nonempty":
                assert chunk.filename == nano_dy
                assert chunk.entrystart in [0, 7, 14, 21, 28, 35]
                assert (
                    chunk.entrystop == chunk.entrystart + 7
                    if chunk.entrystart != 35
                    else 40
                )

        def data_manipulation(events):
            dataset = events.metadata["dataset"]
            n_events = len(events)
            assert events.attrs["@events_factory"].access_log == []
            return {dataset: n_events}

        out = run(chunks, data_manipulation)
        assert out == {
            "only_empty": 0,
            "nonempty_and_empty": 40,
            "empty_and_nonempty": 40,
            "only_nonempty": 40,
        }


_good_fileset = {
    "ZJets": {
        "treename": "Events",
        "files": [osp.abspath("tests/samples/nano_dy.root")],
    }
}

_bad_fileset = {
    "Missing": {
        "treename": "Events",
        "files": [osp.abspath("tests/samples/non_existent.root")],
    }
}


class _RecoverableExecutor(ExecutorBase):
    """Deterministic stand-in for a ``recoverable=True`` executor: process items
    in order, hand back the accumulator built so far with the first exception."""

    def __call__(self, items, function, accumulator):
        for item in items:
            try:
                accumulator = processor.accumulate([function(item)], accumulator)
            except Exception as e:
                return accumulator, e
        return accumulator, 0


def _fail_on_third_chunk(events):
    if events.metadata["entrystart"] == 20:
        raise RuntimeError("simulated chunk failure")
    return {"nevents": len(events)}


@pytest.mark.parametrize("filetype", ["ttree", "rntuple", "parquet"])
def test_preprocessing_cache_smaller_than_fileset(filetype):
    # the metadata cache is bounded, so a fileset larger than it used to lose
    # the just-fetched metadata of the earliest files to eviction, see #1614
    suffix = {"ttree": ".root", "rntuple": "_rntuple.root", "parquet": ".parquet"}[
        filetype
    ]
    runner_format = "parquet" if filetype == "parquet" else "root"
    nano_dy = f"tests/samples/nano_dy{suffix}"

    # FileMeta is keyed on (dataset, filename, treename), so the same file under
    # distinct dataset names gives distinct cache entries
    n_datasets = 4
    fileset = {f"dataset{i}": {"files": {nano_dy: "Events"}} for i in range(n_datasets)}

    run = processor.Runner(
        executor=processor.IterativeExecutor(),
        schema=schemas.NanoAODSchema,
        chunksize=1000000,
        format=runner_format,
        metadata_cache=LRUCache(n_datasets - 2),
    )
    chunks = list(run.preprocess(fileset))

    assert len(chunks) == n_datasets
    assert {chunk.dataset for chunk in chunks} == set(fileset)
    assert all(chunk.entrystop > 0 for chunk in chunks)


def _xs(events):
    return {"xs": {events.metadata["xs"]}}


def test_user_metadata_not_stale_from_metadata_cache():
    # the metadata cache is keyed on (dataset, filename, treename) only, so a later
    # run with different user metadata for the same file must not see the old values
    run = processor.Runner(
        executor=processor.IterativeExecutor(),
        schema=schemas.NanoAODSchema,
        metadata_cache={},
    )
    for xs in (1.0, 2.0):
        fileset = {
            "dy": {
                "files": {"tests/samples/nano_dy.root": "Events"},
                "metadata": {"xs": xs},
            }
        }
        assert run(fileset, _xs) == {"xs": {xs}}


@pytest.mark.parametrize(
    "executor", [processor.IterativeExecutor, processor.FuturesExecutor]
)
def test_use_result_type_ok(executor):
    """use_result_type=True returns Ok(output) on a successful run."""
    run = processor.Runner(
        executor=executor(),
        schema=schemas.NanoAODSchema,
        use_result_type=True,
        skipbadfiles=True,
    )
    processor_instance = NanoEventsProcessor(mode="eager")
    result = run(
        _good_fileset, processor_instance=processor_instance, treename="Events"
    )
    assert isinstance(result, Ok), f"Expected Ok, got {result!r}"
    assert result.is_ok()
    out = result.unwrap()
    assert "cutflow" in out


@pytest.mark.parametrize(
    "executor", [processor.IterativeExecutor, processor.FuturesExecutor]
)
def test_use_result_type_err(executor):
    """use_result_type=True returns Err(exception) for an exception type
    matching skipbadfiles instead of raising."""
    run = processor.Runner(
        executor=executor(),
        schema=schemas.NanoAODSchema,
        use_result_type=True,
        skipbadfiles=True,  # default tuple matches OSError → FileNotFoundError
    )
    processor_instance = NanoEventsProcessor(mode="eager")
    result = run(_bad_fileset, processor_instance=processor_instance, treename="Events")
    assert isinstance(result, Err), f"Expected Err, got {result!r}"
    assert result.is_err()
    assert isinstance(result.exception, BaseException)


@pytest.mark.parametrize(
    "executor", [processor.IterativeExecutor, processor.FuturesExecutor]
)
def test_use_result_type_run_method_ok(executor):
    """use_result_type=True also works when calling run() directly."""
    run = processor.Runner(
        executor=executor(),
        schema=schemas.NanoAODSchema,
        use_result_type=True,
        skipbadfiles=True,
    )
    processor_instance = NanoEventsProcessor(mode="eager")
    result = run.run(
        _good_fileset, processor_instance=processor_instance, treename="Events"
    )
    assert isinstance(result, Ok), f"Expected Ok, got {result!r}"
    assert result.unwrap() is not None


@pytest.mark.parametrize(
    "executor", [processor.IterativeExecutor, processor.FuturesExecutor]
)
def test_use_result_type_run_method_err(executor):
    """use_result_type=True via run() returns Err for matching exception types."""
    run = processor.Runner(
        executor=executor(),
        schema=schemas.NanoAODSchema,
        use_result_type=True,
        skipbadfiles=True,
    )
    processor_instance = NanoEventsProcessor(mode="eager")
    result = run.run(
        _bad_fileset, processor_instance=processor_instance, treename="Events"
    )
    assert isinstance(result, Err), f"Expected Err, got {result!r}"
    assert isinstance(result.exception, BaseException)


def test_err_carries_partial_value():
    """Err.value preserves a partial accumulator passed alongside the exception."""
    boom = ValueError("boom")
    err = Err(boom, value={"out": "partial", "metrics": {"chunks": 3}})
    assert err.is_err()
    assert err.exception is boom
    assert err.value == {"out": "partial", "metrics": {"chunks": 3}}


def test_err_value_defaults_to_none():
    err = Err(RuntimeError("no partial"))
    assert err.value is None


def test_use_result_type_err_preserves_partial_recoverable_output():
    """When a recoverable executor surfaces a matching exception via
    wrapped_out['exception'], __call__ returns Err(value=partial_output)
    instead of dropping the partial."""
    run = processor.Runner(
        executor=processor.IterativeExecutor(),
        schema=schemas.NanoAODSchema,
        savemetrics=True,
        use_result_type=True,
        skipbadfiles=(RuntimeError,),
    )

    boom = RuntimeError("simulated partial failure")
    partial_out = {"cutflow": {"events": 42}}
    metrics = {"chunks": 1}

    def fake_run(**kwargs):
        return Ok(
            {
                "out": partial_out,
                "metrics": metrics,
                "exception": boom,
            }
        )

    run.run = fake_run
    result = run(
        {"x": {"files": {"f.root": "Events"}}},
        processor_instance=NanoEventsProcessor(mode="eager"),
    )
    assert isinstance(result, Err), f"Expected Err, got {result!r}"
    assert result.exception is boom
    assert result.value == (partial_out, metrics)


def test_use_result_type_recoverable_non_matching_propagates():
    """A recoverable exception that doesn't match skipbadfiles' filter must
    still propagate (it's a real bug, not an expected failure)."""
    run = processor.Runner(
        executor=_RecoverableExecutor(),
        schema=schemas.NanoAODSchema,
        chunksize=10,
        use_result_type=True,
        skipbadfiles=(OSError,),  # filter doesn't include the RuntimeError below
    )
    with pytest.raises(Exception) as excinfo:
        run(_good_fileset, processor_instance=_fail_on_third_chunk)
    assert isinstance(excinfo.value.__cause__, RuntimeError)


def test_use_result_type_run_non_matching_propagates():
    """A non-matching exception raised inside _run must propagate, not become Err."""
    run = processor.Runner(
        executor=processor.IterativeExecutor(),
        schema=schemas.NanoAODSchema,
        use_result_type=True,
        skipbadfiles=(OSError,),
    )
    # An empty/invalid fileset triggers ValueError in _run; ValueError is not
    # OSError, so it must propagate rather than be captured as Err.
    with pytest.raises(ValueError):
        run.run({}, processor_instance=NanoEventsProcessor(mode="eager"))


def test_use_result_type_matches_through_exception_chain():
    """A wrapped exception whose __cause__ matches skipbadfiles must become Err,
    consistent with automatic_retries' chain-based matching."""
    run = processor.Runner(
        executor=processor.IterativeExecutor(),
        schema=schemas.NanoAODSchema,
        use_result_type=True,
        skipbadfiles=(OSError,),
    )

    # head=RuntimeError, cause=OSError; head doesn't match the filter but cause does.
    cause = OSError("disk gone")
    head = RuntimeError("processor blew up")
    head.__cause__ = cause

    def fake_run(**kwargs):
        return Ok({"out": {"x": 1}, "exception": head})

    run.run = fake_run
    result = run(
        {"x": {"files": {"f.root": "Events"}}},
        processor_instance=NanoEventsProcessor(mode="eager"),
    )
    assert isinstance(result, Err), f"Expected Err, got {result!r}"
    assert result.exception is head


def test_use_result_type_requires_skipbadfiles():
    """use_result_type=True must be paired with skipbadfiles."""
    with pytest.raises(ValueError, match="requires skipbadfiles"):
        processor.Runner(
            executor=processor.IterativeExecutor(),
            use_result_type=True,
        )

    # accepted shapes
    processor.Runner(
        executor=processor.IterativeExecutor(),
        use_result_type=True,
        skipbadfiles=True,
    )
    processor.Runner(
        executor=processor.IterativeExecutor(),
        use_result_type=True,
        skipbadfiles=(FileNotFoundError,),
    )


def _one(x):
    return {"n": 1}


def _one_or_fail_late(x):
    if x == 5:
        time.sleep(1)
        raise RuntimeError("simulated failure")
    return {"n": 1}


def test_futures_recoverable_keeps_locally_merged_results():
    # with merging=False the watcher merges finished jobs as it goes, and that
    # partial result used to be dropped when a later job failed
    ex = processor.FuturesExecutor(
        workers=2, recoverable=True, compression=None, status=False
    )
    out, exc = ex(list(range(6)), _one_or_fail_late, None)
    assert isinstance(exc, RuntimeError)
    assert out == {"n": 5}


def test_processor_compression_none_runs():
    # Bug 11: processor_compression=None must not feed raw processor to lz4f.decompress
    run = processor.Runner(
        executor=processor.IterativeExecutor(),
        schema=schemas.NanoAODSchema,
        processor_compression=None,
    )
    out = run(
        _good_fileset,
        processor_instance=NanoEventsProcessor(mode="eager"),
        treename="Events",
    )
    assert out["cutflow"]["ZJets_pt"] == 18
    assert out["cutflow"]["ZJets_mass"] == 6


@pytest.mark.parametrize("seam", ["metadata", "run"])
def test_uproot_options_timeout(seam):
    # Bug 21: a timeout inside uproot_options must not be passed twice to uproot.open
    from coffea.processor.executor import FileMeta, Runner

    if seam == "metadata":
        item = FileMeta("ZJets", osp.abspath("tests/samples/nano_dy.root"), "Events")
        out = Runner.metadata_fetcher_root(60, False, {"timeout": 30}, item)
        (fetched,) = out
        assert fetched.metadata["numentries"] == 40
    else:
        run = processor.Runner(
            executor=processor.IterativeExecutor(),
            schema=schemas.NanoAODSchema,
        )
        out = run(
            _good_fileset,
            processor_instance=NanoEventsProcessor(mode="eager"),
            treename="Events",
            uproot_options={"timeout": 30},
        )
        assert out["cutflow"]["ZJets_pt"] == 18


@pytest.mark.parametrize("skipbadfiles", [False, (ValueError,)])
def test_automatic_retries_retry_without_skipbadfiles(skipbadfiles):
    # Bug 22: retries must happen regardless of skipbadfiles
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ValueError("transient")
        return "ok"

    out = processor.Runner.automatic_retries(3, skipbadfiles, flaky)
    assert out == "ok"
    assert calls["n"] == 3


@pytest.mark.parametrize("form", ["int", "class", "instance", "bool"])
def test_futures_mergepool_forms(form):
    # Bug 25: every documented mergepool form must work and not mutate self.mergepool
    import concurrent.futures as cf

    mp = {
        "int": lambda: 2,
        "class": lambda: cf.ProcessPoolExecutor,
        "instance": lambda: cf.ProcessPoolExecutor(max_workers=2),
        "bool": lambda: True,
    }[form]()
    try:
        ex = processor.FuturesExecutor(
            workers=2, merging=True, mergepool=mp, compression=None, status=False
        )
        out, code = ex(list(range(6)), _one, None)
        assert out == {"n": 6}
        assert code == 0
        assert ex.mergepool is mp
        if form == "instance":
            assert mp.submit(abs, -1).result() == 1
    finally:
        if isinstance(mp, cf.Executor):
            mp.shutdown()


def test_recoverable_partial_output_reachable_in_default_path():
    # Bug 47: use_result_type=False must not silently drop a captured exception,
    # but recoverable=True promises the already-completed work back with it
    run = processor.Runner(
        executor=_RecoverableExecutor(),
        schema=schemas.NanoAODSchema,
        chunksize=10,
    )
    with pytest.raises(Exception) as excinfo:
        run(_good_fileset, processor_instance=_fail_on_third_chunk)
    assert isinstance(excinfo.value.__cause__, RuntimeError)
    assert excinfo.value.partial_output == {"nevents": 20}

    # run() is documented to propagate as well, not to hand back a dict with the
    # exception tucked inside it
    with pytest.raises(Exception) as excinfo:
        run.run(_good_fileset, processor_instance=_fail_on_third_chunk)
    assert excinfo.value.partial_output == {"nevents": 20}


def test_tailtimeout_deprecation_warns_once():
    # copy() rebuilds the executor internally; that is not a second occasion to
    # deprecate an argument the user passed once
    with pytest.warns(DeprecationWarning) as record:
        processor.FuturesExecutor(tailtimeout=5).copy(unit="chunk")
    assert sum(issubclass(w.category, DeprecationWarning) for w in record) == 1


def test_maxchunks_limits_preprocess_file_opening():
    # Bug 56: maxchunks=1 must not open every file during preprocessing
    fileset = {
        "ZJets": {
            "treename": "Events",
            "files": [
                osp.abspath("tests/samples/nano_dy.root"),
                osp.abspath("tests/samples/non_existent.root"),
            ],
        }
    }
    run = processor.Runner(
        executor=processor.IterativeExecutor(retries=0),
        schema=schemas.NanoAODSchema,
        maxchunks=1,
    )
    chunks = list(run.preprocess(fileset))
    assert len(chunks) == 1
    assert chunks[0].filename.endswith("nano_dy.root")


def test_maxchunks_with_skipbadfiles_looks_past_a_bad_file():
    # a bad file at the head of the list must not eat the maxchunks budget
    fileset = {
        "ZJets": {
            "treename": "Events",
            "files": [
                osp.abspath("tests/samples/non_existent.root"),
                osp.abspath("tests/samples/nano_dy.root"),
            ],
        }
    }
    run = processor.Runner(
        executor=processor.IterativeExecutor(retries=0),
        schema=schemas.NanoAODSchema,
        maxchunks=1,
        skipbadfiles=True,
    )
    chunks = list(run.preprocess(fileset))
    assert len(chunks) == 1
    assert chunks[0].filename.endswith("nano_dy.root")


def test_watcher_recompresses_only_on_change(monkeypatch):
    # Bug 55: the running accumulator must not be recompressed on idle poll cycles
    from coffea.processor import executor as ex_mod

    item = ex_mod._compress({"n": 1}, 1)
    calls = {"n": 0}
    real_compress = ex_mod._compress

    def counting(value, compression):
        calls["n"] += 1
        return real_compress(value, compression)

    monkeypatch.setattr(ex_mod, "_compress", counting)

    class StubExec:
        desc = "Processing"
        unit = "items"
        merging = False
        compression = 1

    class StubFH:
        def __init__(self):
            self.running = 1
            self.done = {"futures": 0, "merges": 0}
            self.completed = []
            self.futures = []
            self.merges = []
            self._polls = 0

        def update(self):
            self._polls += 1
            if self._polls >= 3:
                self.completed = [item]
                self.running = 0

        def fetch(self, n):
            batch = self.completed[:n]
            self.completed = self.completed[n:]
            return batch

    out = ex_mod._watcher(StubFH(), StubExec(), lambda b: b, None)
    assert calls["n"] == 1
    assert ex_mod._decompress(out) == {"n": 1}


@pytest.fixture
def fake_dask_clients(monkeypatch):
    """Records every Client the Runner auto-creates, without a real cluster."""
    from coffea.processor import executor as ex_mod

    created = []

    class FakeClient:
        def __init__(self, **kwargs):
            self.closed = False
            created.append(self)

        def close(self):
            self.closed = True

    class FakeDistributed:
        class client:
            Client = FakeClient

    monkeypatch.setattr(ex_mod, "_import_distributed", lambda: FakeDistributed)
    return created


def test_auto_dask_client_single_and_cleanup(fake_dask_clients):
    # Bug 24: at most one auto-created dask Client, assigned to both executors and
    # cleaned up afterwards
    created = fake_dask_clients

    executor = processor.DaskExecutor()
    runner = processor.Runner(executor=executor)
    assert executor.client is None
    with runner._auto_dask_client() as client:
        assert client is created[0]
        assert executor.client is client
        assert runner.pre_executor.client is client
        assert len(created) == 1
    assert len(created) == 1
    assert executor.client is None
    assert created[0].closed is True


def test_auto_dask_client_left_alone_for_dataframes(fake_dask_clients):
    # the lazy dd.DataFrame handed back outlives the call, so the Runner must not
    # own (and close) the client its futures are bound to
    executor = processor.DaskExecutor(use_dataframes=True)
    runner = processor.Runner(executor=executor)
    with runner._auto_dask_client() as client:
        assert client is None
    assert fake_dask_clients == []
    assert executor.client is None


def _write_multi_row_group_parquet(src_path, dst_path, row_group_sizes):
    import pyarrow.parquet as pq

    table = pq.ParquetFile(src_path).read()
    with pq.ParquetWriter(dst_path, table.schema) as writer:
        offset = 0
        for size in row_group_sizes:
            if size > 0:
                writer.write_table(table.slice(offset, size))
            offset += size


def test_use_row_groups_validation():
    from coffea.processor.executor import FileMeta

    with pytest.raises(
        ValueError, match="use_row_groups is only supported for parquet"
    ):
        processor.Runner(
            executor=processor.IterativeExecutor(),
            format="root",
            use_row_groups=True,
        )

    with pytest.raises(ValueError, match="align_clusters is only supported for ROOT"):
        processor.Runner(
            executor=processor.IterativeExecutor(),
            format="parquet",
            align_clusters=True,
        )

    fm = FileMeta(
        "ds",
        "f.parquet",
        None,
        {"numentries": 10, "uuid": b"u", "clusters": [0, 10], "row_groups": [0, 10]},
    )
    assert fm.populated(clusters=True, row_groups=False)
    assert fm.populated(clusters=False, row_groups=True)
    assert not FileMeta(
        "ds", "f.parquet", None, {"numentries": 10, "uuid": b"u"}
    ).populated(row_groups=True)

    with pytest.raises(RuntimeError):
        list(
            FileMeta("ds", "f.parquet", None, {"numentries": 10, "uuid": b"u"}).chunks(
                5, use_row_groups=True
            )
        )

    with pytest.raises(ValueError, match="Cannot enable both"):
        list(fm.chunks(5, align_clusters=True, use_row_groups=True))


def test_metadata_fetcher_parquet_row_groups(tmp_path):
    from coffea.processor.executor import FileMeta

    multi = str(tmp_path / "multi.parquet")
    _write_multi_row_group_parquet("tests/samples/nano_dy.parquet", multi, [10, 10, 20])
    item = FileMeta("ZJets", multi, None)

    (default_meta,) = processor.Runner.metadata_fetcher_parquet(item)
    assert default_meta.metadata["numentries"] == 40
    assert "row_groups" not in default_meta.metadata

    (rg_meta,) = processor.Runner.metadata_fetcher_parquet(item, use_row_groups=True)
    assert rg_meta.metadata["row_groups"] == [0, 10, 20, 40]


@pytest.mark.parametrize(
    "rg_sizes, chunksize, expected_ranges",
    [
        ([10, 10, 5], 8, [(0, 10), (10, 20), (20, 25)]),
        ([10, 10, 5], 15, [(0, 20), (20, 25)]),
        ([40], 7, [(0, 40)]),
    ],
)
def test_preprocessing_parquet_use_row_groups(
    tmp_path, rg_sizes, chunksize, expected_ranges
):
    pq_path = str(tmp_path / "sample.parquet")
    _write_multi_row_group_parquet("tests/samples/nano_dy.parquet", pq_path, rg_sizes)

    runner = processor.Runner(
        executor=processor.IterativeExecutor(),
        schema=schemas.NanoAODSchema,
        chunksize=chunksize,
        use_row_groups=True,
        format="parquet",
    )
    chunks = list(
        runner.preprocess({"ZJets": {"treename": "Events", "files": [pq_path]}})
    )
    assert [(c.entrystart, c.entrystop) for c in chunks] == expected_ranges


def test_preprocessing_parquet_use_row_groups_empty_files(tmp_path):
    import pyarrow.parquet as pq

    zero_rg_empty = str(tmp_path / "zero_rg_empty.parquet")
    schema = pq.ParquetFile("tests/samples/nano_dy.parquet").schema_arrow
    with pq.ParquetWriter(zero_rg_empty, schema):
        pass

    runner = processor.Runner(
        executor=processor.IterativeExecutor(),
        schema=schemas.NanoAODSchema,
        chunksize=7,
        use_row_groups=True,
        format="parquet",
    )
    chunks = list(
        runner.preprocess(
            {
                "one_empty_rg": {
                    "treename": "Events",
                    "files": ["tests/samples/nano_dy_empty.parquet"],
                },
                "zero_empty_rg": {
                    "treename": "Events",
                    "files": [zero_rg_empty],
                },
            }
        )
    )
    assert [(c.dataset, c.entrystart, c.entrystop) for c in chunks] == [
        ("one_empty_rg", 0, 0),
        ("zero_empty_rg", 0, 0),
    ]


def test_parquet_use_row_groups_avoids_wasted_reads_and_matches_results(
    tmp_path, monkeypatch
):
    import pyarrow.parquet as pq

    multi = str(tmp_path / "multi_dy.parquet")
    _write_multi_row_group_parquet("tests/samples/nano_dy.parquet", multi, [15, 15, 10])

    read_calls = []
    read_rg_calls = []
    orig_read = pq.ParquetFile.read
    orig_read_rg = pq.ParquetFile.read_row_groups

    def spy_read(self, columns=None, use_threads=True, **kwargs):
        if self.metadata.num_row_groups == 3:
            read_calls.append(columns)
        return orig_read(self, columns=columns, use_threads=use_threads, **kwargs)

    def spy_read_rg(self, row_groups, columns=None, use_threads=True, **kwargs):
        if self.metadata.num_row_groups == 3:
            read_rg_calls.append((tuple(row_groups), tuple(columns or ())))
        return orig_read_rg(
            self, row_groups, columns=columns, use_threads=use_threads, **kwargs
        )

    monkeypatch.setattr(pq.ParquetFile, "read", spy_read)
    monkeypatch.setattr(pq.ParquetFile, "read_row_groups", spy_read_rg)

    runner = processor.Runner(
        executor=processor.IterativeExecutor(),
        schema=schemas.NanoAODSchema,
        chunksize=12,
        use_row_groups=True,
        format="parquet",
    )
    out = runner(
        {
            "ZJets": {
                "treename": "Events",
                "files": [multi],
                "metadata": {"checkusermeta": True, "someusermeta": "hello"},
            }
        },
        processor_instance=NanoEventsProcessor(mode="virtual", check_filehandle=True),
        treename="Events",
    )
    assert out["cutflow"]["ZJets_pt"] == 18
    assert out["cutflow"]["ZJets_mass"] == 6
    assert read_calls == []
    assert any(rgs == (0,) for rgs, _ in read_rg_calls)
    assert any(rgs == (1,) for rgs, _ in read_rg_calls)
    assert any(rgs == (2,) for rgs, _ in read_rg_calls)


def test_parquet_use_row_groups_maxchunks_and_cache_upgrade(tmp_path):
    multi = str(tmp_path / "multi_dy.parquet")
    _write_multi_row_group_parquet("tests/samples/nano_dy.parquet", multi, [15, 15, 10])
    fileset = {"ZJets": {"treename": "Events", "files": [multi]}}
    cache = {}

    plain = processor.Runner(
        executor=processor.IterativeExecutor(),
        schema=schemas.NanoAODSchema,
        chunksize=8,
        use_row_groups=False,
        format="parquet",
        metadata_cache=cache,
    )
    plain_chunks = list(plain.preprocess(fileset))
    assert len(plain_chunks) == 5

    aligned = processor.Runner(
        executor=processor.IterativeExecutor(),
        schema=schemas.NanoAODSchema,
        chunksize=8,
        use_row_groups=True,
        maxchunks=2,
        format="parquet",
        metadata_cache=cache,
    )
    aligned_chunks = list(aligned.preprocess(fileset))
    assert [(c.entrystart, c.entrystop) for c in aligned_chunks] == [
        (0, 15),
        (15, 30),
    ]

    all_chunks_runner = processor.Runner(
        executor=processor.IterativeExecutor(),
        schema=schemas.NanoAODSchema,
        chunksize=8,
        use_row_groups=True,
        maxchunks=10,
        format="parquet",
        metadata_cache=cache,
    )
    assert [
        (c.entrystart, c.entrystop) for c in all_chunks_runner.preprocess(fileset)
    ] == [
        (0, 15),
        (15, 30),
        (30, 40),
    ]


def test_parquet_use_row_groups_skipbadfiles_and_futures(tmp_path):
    multi = str(tmp_path / "multi_dy.parquet")
    _write_multi_row_group_parquet("tests/samples/nano_dy.parquet", multi, [15, 15, 10])
    fileset = {
        "ZJets": {
            "treename": "Events",
            "files": [
                str(tmp_path / "missing.parquet"),
                multi,
            ],
        }
    }
    runner = processor.Runner(
        executor=processor.FuturesExecutor(workers=2),
        schema=schemas.NanoAODSchema,
        chunksize=12,
        use_row_groups=True,
        skipbadfiles=True,
        format="parquet",
    )
    out = runner(fileset, processor_instance=NanoEventsProcessor(mode="virtual"))
    assert out["cutflow"]["ZJets_pt"] == 18
    assert out["cutflow"]["ZJets_mass"] == 6
