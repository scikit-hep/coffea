import os.path as osp
import time

import pyarrow
import pytest
import uproot
from cachetools import LRUCache

from coffea import processor
from coffea.nanoevents import schemas
from coffea.processor import Err, Ok
from coffea.processor.executor import ExecutorBase, UprootMissTreeError, WorkItem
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


@pytest.mark.parametrize("mode", ["eager", "virtual"])
def test_root_file_reused_across_chunks(monkeypatch, mode):
    fileset = {
        "ZJets": {
            "treename": "Events",
            "files": [osp.abspath("tests/samples/nano_dy.root")],
        }
    }
    whole = processor.Runner(
        executor=processor.IterativeExecutor(), schema=schemas.NanoAODSchema
    )(fileset, processor_instance=NanoEventsProcessor(mode=mode))

    run = processor.Runner(
        executor=processor.IterativeExecutor(),
        schema=schemas.NanoAODSchema,
        chunksize=7,
    )
    chunks = list(run.preprocess(fileset))
    assert len(chunks) > 1

    opened = []
    init = uproot.reading.ReadOnlyFile.__init__

    def counted(self, *args, **kwargs):
        opened.append(args[0])
        init(self, *args, **kwargs)

    monkeypatch.setattr(uproot.reading.ReadOnlyFile, "__init__", counted)
    out = run(chunks, processor_instance=NanoEventsProcessor(mode=mode))

    assert len(opened) == 1
    assert out["cutflow"] == whole["cutflow"]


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


def test_automatic_retries_reports_skipped_item():
    def missing(item):
        raise FileNotFoundError("gone")

    # DaskExecutor passes (item, heavy_input)
    for arg in ("chunk", ("chunk", b"processor")):
        out = processor.Runner.automatic_retries(
            0, True, missing, arg, report_skipped=True
        )
        assert out == {"failed": {"chunk": "FileNotFoundError: gone"}}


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


def _count_events(events):
    return {"nevents": len(events)}


@pytest.mark.parametrize(
    "executor", [processor.IterativeExecutor, processor.FuturesExecutor]
)
def test_failed_chunks_reported_and_resubmitted(executor):
    run = processor.Runner(
        executor=executor(retries=0),
        schema=schemas.NanoAODSchema,
        chunksize=10,
        savemetrics=True,
        skipbadfiles=(RuntimeError,),
    )
    out, metrics = run(_good_fileset, processor_instance=_fail_on_third_chunk)
    assert out == {"nevents": 30}
    failed = metrics["failed"]
    assert [(c.entrystart, c.entrystop) for c in failed] == [(20, 30)]
    assert list(failed.values()) == ["RuntimeError: simulated chunk failure"]

    out, metrics = run(list(failed), processor_instance=_count_events)
    assert out == {"nevents": 10}
    assert metrics["failed"] == {}


class _StopsAfterFirstChunk(ExecutorBase):
    def __call__(self, items, function, accumulator):
        out = processor.accumulate([function(items[0])], accumulator)
        return out, OSError("lost the other chunks")


def test_chunks_never_run_reported_without_reason():
    run = processor.Runner(
        executor=_StopsAfterFirstChunk(),
        schema=schemas.NanoAODSchema,
        chunksize=10,
        skipbadfiles=True,
    )
    out = run.run(_good_fileset, processor_instance=_count_events)
    assert out["out"] == {"nevents": 10}
    assert sorted((c.entrystart, r) for c, r in out["failed"].items()) == [
        (10, None),
        (20, None),
        (30, None),
    ]


def _tens_or_fail(x):
    if x == 3:
        raise ValueError("bad item")
    return {"n": 10 * x}


@pytest.mark.parametrize(
    "executor", [processor.IterativeExecutor, processor.FuturesExecutor]
)
def test_executor_map_only(executor):
    ex = executor(reduce=False, status=False)
    assert ex([], _tens_or_fail, None) == ([], 0)
    results, code = ex(list(range(5)), _tens_or_fail, None)
    assert code == 0
    assert [r.unwrap() for r in results if r.is_ok()] == [
        {"n": 0},
        {"n": 10},
        {"n": 20},
        {"n": 40},
    ]
    assert results[3].is_err()
    assert isinstance(results[3].exception, ValueError)


@pytest.mark.parametrize(
    "executor", [processor.IterativeExecutor, processor.FuturesExecutor]
)
def test_runner_map_only(executor):
    run = processor.Runner(
        executor=executor(reduce=False, retries=0),
        schema=schemas.NanoAODSchema,
        chunksize=10,
        savemetrics=True,
        skipbadfiles=(RuntimeError,),
    )
    out, metrics = run(_good_fileset, processor_instance=_fail_on_third_chunk)
    assert sorted((c.entrystart, o) for c, o in out.items()) == [
        (0, {"nevents": 10}),
        (10, {"nevents": 10}),
        (30, {"nevents": 10}),
    ]
    assert {c.entrystart: r for c, r in metrics["failed"].items()} == {
        20: "RuntimeError: simulated chunk failure"
    }
    assert metrics["entries"] == 30
    assert metrics["chunks"] == 4

    third = [c for c in run.preprocess(_good_fileset) if c.entrystart == 20]
    with pytest.raises(ValueError, match="No chunks returned results"):
        run(third, processor_instance=_fail_on_third_chunk)


class _MapLosesSecondItem(ExecutorBase):
    def __call__(self, items, function, accumulator):
        return [
            Err(OSError("worker lost")) if i == 1 else Ok(function(item))
            for i, item in enumerate(items)
        ], 0


def test_runner_map_only_reports_executor_failures():
    run = processor.Runner(
        executor=_MapLosesSecondItem(reduce=False),
        schema=schemas.NanoAODSchema,
        chunksize=10,
        savemetrics=True,
        skipbadfiles=True,
    )
    out, metrics = run(_good_fileset, processor_instance=_count_events)
    assert sorted(c.entrystart for c in out) == [0, 20, 30]
    assert {c.entrystart: r for c, r in metrics["failed"].items()} == {
        10: "OSError: worker lost"
    }


def test_map_only_unsupported():
    with pytest.raises(NotImplementedError, match="reduce=False"):
        processor.TaskVineExecutor(reduce=False)
    with pytest.raises(ValueError, match="requires reduce=True"):
        processor.DaskExecutor(use_dataframes=True, reduce=False)([], abs, None)
    assert processor.DaskExecutor(reduce=False)([], abs, None) == ([], 0)


@pytest.mark.dask_client
def test_dask_map_only(dask_client):
    run = processor.Runner(
        executor=processor.DaskExecutor(
            client=dask_client, reduce=False, retries=0, status=False
        ),
        schema=schemas.NanoAODSchema,
        chunksize=20,
    )
    chunks = list(run.preprocess(_good_fileset))
    missing = WorkItem(
        "ZJets",
        osp.abspath("tests/samples/non_existent.root"),
        "Events",
        0,
        20,
        chunks[0].fileuuid,
    )
    # the failing chunk doesn't stop the others, it is raised once they are done
    with pytest.raises(Exception, match="Failed to open file") as excinfo:
        run(chunks + [missing], processor_instance=NanoEventsProcessor(mode="virtual"))
    assert set(excinfo.value.partial_output) == set(chunks)

    # chunks given twice share a Dask future
    out = run(chunks + chunks[:1], processor_instance=_count_events)
    assert out == {chunk: {"nevents": 20} for chunk in chunks}


@pytest.mark.dask_client
@pytest.mark.parametrize("worker_affinity", [False, True])
def test_dask_map_only_keeps_order(dask_client, worker_affinity):
    items = [WorkItem("d", "f", "t", i, i + 1, b"") for i in range(10)]
    executor = processor.DaskExecutor(
        client=dask_client, reduce=False, status=False, worker_affinity=worker_affinity
    )
    results, e = executor(items, lambda item: item.entrystart, None)
    assert [result.unwrap() for result in results] == list(range(10))
    assert e == 0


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


def test_parquet_align_row_groups(tmp_path):
    import pyarrow.parquet as pq

    with pytest.raises(
        ValueError, match="align_row_groups is only supported for parquet"
    ):
        processor.Runner(
            executor=processor.IterativeExecutor(),
            format="root",
            align_row_groups=True,
        )

    multi = str(tmp_path / "multi_dy.parquet")
    table = pq.ParquetFile("tests/samples/nano_dy.parquet").read()
    with pq.ParquetWriter(multi, table.schema) as writer:
        writer.write_table(table.slice(0, 15))
        writer.write_table(table.slice(15, 15))
        writer.write_table(table.slice(30, 10))

    runner = processor.Runner(
        executor=processor.IterativeExecutor(),
        schema=schemas.NanoAODSchema,
        chunksize=12,
        align_row_groups=True,
        format="parquet",
    )
    fileset = {"ZJets": {"treename": "Events", "files": [multi]}}
    assert [(c.entrystart, c.entrystop) for c in runner.preprocess(fileset)] == [
        (0, 15),
        (15, 30),
        (30, 40),
    ]
    out = runner(fileset, processor_instance=NanoEventsProcessor(mode="virtual"))
    assert out["cutflow"]["ZJets_pt"] == 18
    assert out["cutflow"]["ZJets_mass"] == 6
