import sys
import os.path as osp
import pytest
from cachetools import LRUCache
from coffea import processor
from coffea.nanoevents import schemas
from coffea.processor.executor import UprootMissTreeError

if sys.platform.startswith("win"):
    pytest.skip("skipping tests that only function in linux", allow_module_level=True)


class _XsProcessor(processor.ProcessorABC):
    def process(self, events):
        return {"xs": {events.metadata["xs"]}}

    def postprocess(self, accumulator):
        return accumulator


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
            "dy": {"files": ["tests/samples/nano_dy.root"], "metadata": {"xs": xs}}
        }
        assert run(fileset, "Events", _XsProcessor()) == {"xs": {xs}}


@pytest.mark.parametrize("filetype", ["root", "parquet"])
@pytest.mark.parametrize("skipbadfiles", [True, False])
@pytest.mark.parametrize("maxchunks", [1, None])
@pytest.mark.parametrize("chunksize", [100000, 5])
@pytest.mark.parametrize("schema", [None, schemas.BaseSchema])
@pytest.mark.parametrize(
    "executor", [processor.IterativeExecutor, processor.FuturesExecutor]
)
def test_dataframe_analysis(
    executor, schema, chunksize, maxchunks, skipbadfiles, filetype
):
    from coffea.processor.test_items import NanoTestProcessor

    filelist = {
        "ZJets": [osp.abspath(f"tests/samples/nano_dy.{filetype}")],
        "Data": [osp.abspath(f"tests/samples/nano_dimuon.{filetype}")],
    }

    executor = executor()
    run = processor.Runner(
        executor=executor,
        schema=schema,
        chunksize=chunksize,
        maxchunks=maxchunks,
        skipbadfiles=skipbadfiles,
        format=filetype,
    )

    hists = run(filelist, "Events", processor_instance=NanoTestProcessor())

    if maxchunks is None:
        assert hists["cutflow"]["ZJets_pt"] == 18
        assert hists["cutflow"]["ZJets_mass"] == 6
        assert hists["cutflow"]["Data_pt"] == 84
        assert hists["cutflow"]["Data_mass"] == 66
    else:
        assert maxchunks == 1
        print(hists["cutflow"]["ZJets_pt"])
        assert hists["cutflow"]["ZJets_pt"] == 18 if chunksize == 100_000 else 2
        assert hists["cutflow"]["ZJets_mass"] == 6 if chunksize == 100_000 else 1
        assert hists["cutflow"]["Data_pt"] == 84 if chunksize == 100_000 else 13
        assert hists["cutflow"]["Data_mass"] == 66 if chunksize == 100_000 else 12


def _one(x):
    return {"n": 1}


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


@pytest.mark.parametrize("filetype", ["root", "parquet"])
@pytest.mark.parametrize("skipbadfiles", [True, False])
@pytest.mark.parametrize("maxchunks", [None, 1000])
@pytest.mark.parametrize("compression", [None, 0, 2])
@pytest.mark.parametrize(
    "executor", [processor.IterativeExecutor, processor.FuturesExecutor]
)
def test_nanoevents_analysis(executor, compression, maxchunks, skipbadfiles, filetype):
    from coffea.processor.test_items import NanoEventsProcessor

    filelist = {
        "DummyBadMissingFile": {
            "treename": "Events",
            "files": [osp.abspath(f"tests/samples/non_existent.{filetype}")],
        },
        "ZJetsBadMissingTree": {
            "treename": "NotEvents",
            "files": [
                osp.abspath(f"tests/samples/nano_dy.{filetype}"),
                osp.abspath(f"tests/samples/nano_dy_SpecialTree.{filetype}"),
            ],
        },
        "ZJetsBadMissingTreeAllFiles": {
            "treename": "NotEvents",
            "files": [osp.abspath(f"tests/samples/nano_dy.{filetype}")],
        },
        "ZJets": {
            "treename": "Events",
            "files": [osp.abspath(f"tests/samples/nano_dy.{filetype}")],
            "metadata": {"checkusermeta": True, "someusermeta": "hello"},
        },
        "Data": {
            "treename": "Events",
            "files": [osp.abspath(f"tests/samples/nano_dimuon.{filetype}")],
            "metadata": {"checkusermeta": True, "someusermeta2": "world"},
        },
    }

    executor = executor(compression=compression)
    run = processor.Runner(
        executor=executor,
        skipbadfiles=skipbadfiles,
        schema=processor.NanoAODSchema,
        maxchunks=maxchunks,
        format=filetype,
    )

    if skipbadfiles:
        hists = run(filelist, "Events", processor_instance=NanoEventsProcessor())
        assert hists["cutflow"]["ZJets_pt"] == 18
        assert hists["cutflow"]["ZJets_mass"] == 6
        assert hists["cutflow"]["ZJetsBadMissingTree_pt"] == 18
        assert hists["cutflow"]["ZJetsBadMissingTree_mass"] == 6
        assert hists["cutflow"]["Data_pt"] == 84
        assert hists["cutflow"]["Data_mass"] == 66

    else:
        LookForError = (FileNotFoundError, UprootMissTreeError, Exception)
        with pytest.raises(LookForError):
            hists = run(filelist, "Events", processor_instance=NanoEventsProcessor())
        with pytest.raises(LookForError):
            hists = run(filelist, "NotEvents", processor_instance=NanoEventsProcessor())


def test_preprocessing_cache_smaller_than_fileset():
    # the metadata cache is bounded, so a fileset larger than it used to lose
    # the just-fetched metadata of the earliest files to eviction, see #1614
    nano_dy = "tests/samples/nano_dy.root"

    # FileMeta is keyed on (dataset, filename, treename), so the same file under
    # distinct dataset names gives distinct cache entries
    n_datasets = 4
    fileset = {f"dataset{i}": [nano_dy] for i in range(n_datasets)}

    run = processor.Runner(
        executor=processor.IterativeExecutor(),
        schema=schemas.NanoAODSchema,
        chunksize=1000000,
        metadata_cache=LRUCache(n_datasets - 2),
    )
    chunks = list(run.preprocess(fileset, "Events"))

    assert len(chunks) == n_datasets
    assert {chunk.dataset for chunk in chunks} == set(fileset)
    assert all(chunk.entrystop > 0 for chunk in chunks)
