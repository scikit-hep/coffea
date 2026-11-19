import os
import pathlib
import pickle
import subprocess
import sys

import awkward as ak
import pytest
import uproot

if sys.version_info < (3, 11):
    pytest.skip("graphed requires Python 3.11 or newer", allow_module_level=True)

graphed = pytest.importorskip("graphed")
pytest.importorskip("graphed.awkward")

from graphed.awkward import gak  # noqa: E402
from graphed.core.execution import SequentialRunner  # noqa: E402

from coffea.nanoevents import (  # noqa: E402
    BaseSchema,
    NanoAODSchema,
    NanoEventsFactory,
    PFNanoAODSchema,
)
from coffea.nanoevents.factory import _allowed_modes, _map_schema_uproot  # noqa: E402
from coffea.nanoevents.schemas.nanoaod import ScoutingNanoAODSchema  # noqa: E402


def _equal(left, right):
    """Bit-for-bit equality of two ``ak.to_list`` results, with NaN equal to NaN."""
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _equal(left[key], right[key]) for key in left
        )
    if isinstance(left, float) and isinstance(right, float):
        return left == right or (left != left and right != right)
    return type(left) is type(right) and left == right


def assert_same(actual, expected):
    """The parity oracle: same awkward type, and the same values, NaN equal to NaN."""
    assert str(ak.type(actual)) == str(ak.type(expected))
    assert ak.array_equal(actual, expected, equal_nan=True, same_content_types=False)


# ---- the analyses, spelled once and evaluated against both arms ------------------------------
# Each takes the events array and the array library to use on it (``ak`` eagerly, ``gak``
# deferred), and returns one row-wise output, so partitioning it concatenates.


def a_field(events, xp):
    return events.Muon.pt


def a_plain_property(events, xp):
    return events.Jet.isTight


def a_vector_behavior(events, xp):
    return events.Muon.pvec.rho


def a_vector_sum(events, xp):
    return events.Muon.sum().mass


def a_delta_r(events, xp):
    return events.Muon.delta_r(events.Muon.matched_jet)


def a_metric_table(events, xp):
    return events.Jet.metric_table(events.Muon)


def a_metric_table_combinations(events, xp):
    _metric, (left, _right) = events.Jet.metric_table(
        events.Muon, return_combinations=True
    )
    return left.pt


def a_nearest(events, xp):
    return events.Electron.nearest(events.Jet).pt


def a_matched_jet(events, xp):
    return events.Muon.matched_jet.pt


def a_matched_muons(events, xp):
    return events.Jet.matched_muons.pt


def a_gen_parent(events, xp):
    return events.GenPart.parent.pdgId


def a_gen_children(events, xp):
    return events.GenPart.children.pdgId


def a_gen_distinct_parent(events, xp):
    return events.GenPart.distinctParent.pdgId


def a_tuple_key(events, xp):
    return events.Jet[:, :2].pt


def a_count_only(events, xp):
    return xp.num(events.Jet, axis=1)


NANOAOD_ANALYSES = [
    a_field,
    a_plain_property,
    a_vector_behavior,
    a_vector_sum,
    a_delta_r,
    a_metric_table,
    a_metric_table_combinations,
    a_nearest,
    a_matched_jet,
    a_matched_muons,
    a_gen_parent,
    a_gen_children,
    a_gen_distinct_parent,
    a_tuple_key,
    a_count_only,
]


def a_constituents(events, xp):
    return events.Jet.constituents.pf.pt


PFNANO_ANALYSES = [
    a_field,
    a_constituents,
    a_matched_muons,
    a_delta_r,
    a_nearest,
    a_tuple_key,
    a_count_only,
]


def a_scouting_field(events, xp):
    return events.ScoutingJet.pt


def a_scouting_vector_behavior(events, xp):
    return events.ScoutingJet.pvec.rho


def a_scouting_vector_sum(events, xp):
    return events.ScoutingJet.sum().mass


def a_scouting_delta_r(events, xp):
    return events.ScoutingJet.delta_r(events.ScoutingJet)


def a_scouting_count_only(events, xp):
    return xp.num(events.ScoutingFatJet, axis=1)


SCOUTING_ANALYSES = [
    a_scouting_field,
    a_scouting_vector_behavior,
    a_scouting_vector_sum,
    a_scouting_delta_r,
    a_scouting_count_only,
]


# ---- a plan's aggregate: module level, so the plan pickles and a worker can import it ---------
def reduce_to_lists(values):
    return tuple(ak.to_list(value) for value in values)


def combine_lists(left, right):
    if left is None:
        return right
    if right is None:
        return left
    return tuple(a + b for a, b in zip(left, right))


def no_lists():
    return None


def _factory(path, schemaclass, mode, **kwargs):
    return NanoEventsFactory.from_root(
        {path: "Events"}, schemaclass=schemaclass, mode=mode, **kwargs
    )


def _fresh_default():
    """Clear the default graphed Session, so a module fixture's read starts its own."""
    if hasattr(graphed, "new_session"):
        graphed.new_session()


def _both_arms(tests_directory, sample, schemaclass):
    path = os.path.join(tests_directory, "samples", sample)
    return (
        _factory(path, schemaclass, "graphed").events(),
        _factory(path, schemaclass, "eager").events(),
    )


@pytest.fixture(scope="module")
def nanoaod(tests_directory):
    _fresh_default()
    return _both_arms(tests_directory, "nano_dy.root", NanoAODSchema)


@pytest.fixture(scope="module")
def pfnano(tests_directory):
    _fresh_default()
    return _both_arms(tests_directory, "pfnano.root", PFNanoAODSchema)


@pytest.fixture(scope="module")
def scouting(tests_directory):
    _fresh_default()
    return _both_arms(tests_directory, "scouting_nano.root", ScoutingNanoAODSchema)


def test_recorded_ops_point_at_the_analysts_line(tests_directory):
    path = os.path.join(tests_directory, "samples", "nano_dy.root")
    events = _factory(path, NanoAODSchema, "graphed").events()
    muons = events.Muon
    recorded = {
        "source": events,
        "field": muons,
        "method": muons.delta_r(muons),
    }
    here = {how: __file__ for how in recorded}
    assert {
        how: events.session.provenance(array).filename
        for how, array in recorded.items()
    } == here


# ---- the factory arm -------------------------------------------------------------------------
def test_graphed_is_an_allowed_mode_and_imported_lazily():
    clean = subprocess.run(
        [
            sys.executable,
            "-E",
            "-c",
            "import sys, coffea.nanoevents;"
            "print([m for m in sys.modules if m.split('.')[0] == 'graphed'])",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert clean.stdout.strip() == "[]"
    assert "graphed" in _allowed_modes


def test_events_is_a_deferred_coffea_graphed_array(nanoaod):
    events, _eager = nanoaod
    assert isinstance(events, graphed.Array)
    assert isinstance(events.session, graphed.Session)
    # coffea installs its own Array subclass through the backend, which is what routes behaviors
    assert type(events) is events.session.backend.array_type()
    assert type(events) is not graphed.Array


def test_recording_reads_no_event_data(tests_directory, monkeypatch):
    reads = []
    unpatched = _map_schema_uproot.load_buffers

    def counted(self, *args, **kwargs):
        reads.append(args[0])
        return unpatched(self, *args, **kwargs)

    monkeypatch.setattr(_map_schema_uproot, "load_buffers", counted)
    path = os.path.join(tests_directory, "samples", "nano_dy.root")
    events = _factory(path, NanoAODSchema, "graphed").events()
    recorded = events.Muon.matched_jet.pt
    assert reads == []
    # the counter is live: the same recorded output does read once it is materialised
    events.session.materialize(recorded)
    assert len(reads) == 1


def test_recorded_form_equals_the_dask_meta_form(tests_directory):
    pytest.importorskip("dask_awkward")
    path = os.path.join(tests_directory, "samples", "nano_dy.root")
    events = _factory(path, NanoAODSchema, "graphed").events()
    meta = _factory(path, NanoAODSchema, "dask").events()._meta
    assert events.session.form(events).tt.layout.form == meta.layout.form


def test_an_rntuple_records_without_a_saved_form(tests_directory):
    # uproot's RNTuple base form carries no __doc__ or typename parameters.
    path = os.path.join(tests_directory, "samples", "nano_dy_rntuple.root")
    events = _factory(path, NanoAODSchema, "graphed").events()
    ttree = _factory(
        path.replace("_rntuple", ""),
        NanoAODSchema,
        "graphed",
        uproot_options={"name": "ttree"},
    ).events()
    assert sorted(events.fields) == sorted(ttree.fields)
    assert sorted(events.Muon.fields) == sorted(ttree.Muon.fields)


def test_a_nested_rntuple_plan_matches_eager(tests_directory, tmp_path):
    # NanoAOD written as an RNTuple nests each collection in one record field
    eager = _factory(
        os.path.join(tests_directory, "samples", "nano_dy.root"), NanoAODSchema, "eager"
    ).events()
    path = str(tmp_path / "nested_rntuple.root")
    with uproot.recreate(path) as f:
        f.mkrntuple("Events", NanoAODSchema.uproot_writeable(eager))
    events = _factory(path, NanoAODSchema, "graphed").events()
    plan = graphed.aggregate_plan(
        events.Muon.pt,
        events.Muon.matched_jet.pt,
        reduce=reduce_to_lists,
        combine=combine_lists,
        empty=no_lists,
        steps_per_file=2,
    )
    # a worker receives the plan pickled, and the second partition starts past entry 0
    got = SequentialRunner().run(pickle.loads(pickle.dumps(plan))).value
    assert _equal(got, reduce_to_lists([eager.Muon.pt, eager.Muon.matched_jet.pt]))


@pytest.mark.parametrize("analysis", NANOAOD_ANALYSES, ids=lambda a: a.__name__)
def test_an_rntuple_matches_the_eager_ttree(tests_directory, analysis):
    path = os.path.join(tests_directory, "samples", "nano_dy_rntuple.root")
    events = _factory(path, NanoAODSchema, "graphed").events()
    eager = _factory(path.replace("_rntuple", ""), NanoAODSchema, "eager").events()
    # an RNTuple's leaves carry no typename parameter
    assert ak.array_equal(
        events.session.materialize(analysis(events, gak)),
        analysis(eager, ak),
        check_parameters=False,
        equal_nan=True,
    )


@pytest.mark.parametrize("mode", ["dask", "graphed"])
def test_a_string_file_needs_its_tree_in_the_dict_as_in_dask(tests_directory, mode):
    pytest.importorskip("dask_awkward")
    path = os.path.join(tests_directory, "samples", "nano_dy.root")
    with pytest.raises(ValueError, match="paths must be specified"):
        NanoEventsFactory.from_root(
            path, treepath="Events", schemaclass=NanoAODSchema, mode=mode
        ).events()


# ---- parity, materialised -------------------------------------------------------------------
@pytest.mark.parametrize("analysis", NANOAOD_ANALYSES, ids=lambda a: a.__name__)
def test_nanoaod_matches_eager(nanoaod, analysis):
    events, eager = nanoaod
    assert_same(events.session.materialize(analysis(events, gak)), analysis(eager, ak))


@pytest.mark.parametrize("analysis", PFNANO_ANALYSES, ids=lambda a: a.__name__)
def test_pfnano_matches_eager(pfnano, analysis):
    events, eager = pfnano
    assert_same(events.session.materialize(analysis(events, gak)), analysis(eager, ak))


@pytest.mark.parametrize("analysis", SCOUTING_ANALYSES, ids=lambda a: a.__name__)
def test_scouting_matches_eager(scouting, analysis):
    events, eager = scouting
    assert_same(events.session.materialize(analysis(events, gak)), analysis(eager, ak))


@pytest.mark.parametrize("analysis", NANOAOD_ANALYSES, ids=lambda a: a.__name__)
def test_ak_on_deferred_events_records_like_gak(nanoaod, analysis):
    events, eager = nanoaod
    recorded = analysis(events, ak)
    assert isinstance(recorded, graphed.Array)
    assert_same(events.session.materialize(recorded), analysis(eager, ak))


def _parameters_by_node(layout, path=""):
    yield path, layout.parameters
    if isinstance(layout, ak.contents.RecordArray):
        for field in layout.fields:
            yield from _parameters_by_node(layout.content(field), f"{path}.{field}")
    elif hasattr(layout, "content"):
        yield from _parameters_by_node(
            layout.content, f"{path}/{type(layout).__name__}"
        )


def test_nanoaod_parameters_match_eager_at_every_node(nanoaod):
    events, eager = nanoaod
    actual = dict(_parameters_by_node(events.session.materialize(events).layout))
    expected = dict(_parameters_by_node(eager.layout))
    assert actual == expected


def test_branch_typenames_reach_the_schema_off_the_outer_list():
    seen = {}

    class Capture(BaseSchema):
        def __init__(self, base_form, *args):
            seen.update(base_form["typenames"])
            super().__init__(base_form)

    typename = "vector<edm4hep::MCParticleData>"
    form = ak.forms.RecordForm(
        [
            ak.forms.ListOffsetForm(
                "i64",
                ak.forms.NumpyForm("float32"),
                parameters={"__doc__": "doc", "typename": typename},
            ),
            ak.forms.NumpyForm("int32"),
        ],
        ["MCParticles", "nothing"],
    )
    lform, _ = _map_schema_uproot(schemaclass=Capture)(form)
    assert seen == {"MCParticles": typename, "nothing": "unknown"}
    assert lform.content("MCParticles").parameters == {}
    assert lform.content("MCParticles").content.parameters["typename"] == typename


# ---- parity, through a plan -------------------------------------------------------------------
@pytest.mark.parametrize("steps_per_file", [1, 2])
@pytest.mark.parametrize(
    "sample, schemaclass, analyses",
    [
        ("nano_dy.root", NanoAODSchema, NANOAOD_ANALYSES),
        ("pfnano.root", PFNanoAODSchema, PFNANO_ANALYSES),
        ("scouting_nano.root", ScoutingNanoAODSchema, SCOUTING_ANALYSES),
    ],
    ids=["nanoaod", "pfnano", "scouting"],
)
def test_plan_matches_eager(
    tests_directory, sample, schemaclass, analyses, steps_per_file
):
    events, eager = _both_arms(tests_directory, sample, schemaclass)
    plan = graphed.aggregate_plan(
        *(analysis(events, gak) for analysis in analyses),
        reduce=reduce_to_lists,
        combine=combine_lists,
        empty=no_lists,
        steps_per_file=steps_per_file,
    )
    assert len(plan.tasks) == steps_per_file
    result = SequentialRunner().run(plan)
    expected = reduce_to_lists([analysis(eager, ak) for analysis in analyses])
    for analysis, got, want in zip(analyses, result.value, expected):
        assert _equal(got, want), analysis.__name__


def test_plan_read_list_names_the_counter_branch(nanoaod):
    events, eager = nanoaod
    outputs = (events.Muon.pt, gak.num(events.Jet, axis=1))
    plan = graphed.aggregate_plan(
        *outputs,
        reduce=reduce_to_lists,
        combine=combine_lists,
        empty=no_lists,
    )
    # the count-only output reads no Jet leaf, only the counter that gives it its length
    assert tuple(sorted(plan.process.columns)) == ("Muon_pt", "nJet", "nMuon")
    got = SequentialRunner().run(plan).value
    assert _equal(got, reduce_to_lists([eager.Muon.pt, ak.num(eager.Jet, axis=1)]))


def _busy(events):
    # keeps 12 and 15 of the two 20-event halves of nano_dy.root
    return events[events.PV.npvsGood > 20]


def x_matched_gen(events, xp):
    return _busy(events).Jet.matched_gen.pt


def x_parent_parent(events, xp):
    return _busy(events).GenPart.parent.parent.pdgId


def x_distinct_parent(events, xp):
    return _busy(events).GenPart.distinctParent.pdgId


def x_filtered_twice(events, xp):
    busy = _busy(events)
    return busy[xp.num(busy.Jet, axis=1) > 3].Jet.matched_gen.pt


CROSSREFS_AFTER_FILTER = [
    x_matched_gen,
    x_parent_parent,
    x_distinct_parent,
    x_filtered_twice,
]


def _crossref_plan(events, analysis, **kwargs):
    return graphed.aggregate_plan(
        analysis(events, gak),
        reduce=reduce_to_lists,
        combine=combine_lists,
        empty=no_lists,
        steps_per_file=2,
        **kwargs,
    )


@pytest.mark.parametrize("opt_level", [0, None], ids=["opt0", "fused"])
@pytest.mark.parametrize("analysis", CROSSREFS_AFTER_FILTER, ids=lambda a: a.__name__)
def test_a_cross_reference_after_a_filter_matches_eager(nanoaod, analysis, opt_level):
    events, eager = nanoaod
    kwargs = {} if opt_level is None else {"opt_level": opt_level}
    got = SequentialRunner().run(_crossref_plan(events, analysis, **kwargs)).value
    assert _equal(got, reduce_to_lists([analysis(eager, ak)]))


def test_a_cross_reference_after_a_filter_runs_on_a_process_pool(nanoaod):
    local = pytest.importorskip("graphed_exec_local")
    events, eager = nanoaod
    assert events.session.backend.worker_factory()().rows_unaligned(
        "method", {"method": "_apply_global_index"}
    )
    with local.ProcessPoolExecutor(max_workers=2) as pool:
        got = pool.run(_crossref_plan(events, x_matched_gen)).value
    assert _equal(got, reduce_to_lists([x_matched_gen(eager, ak)]))


def test_a_cross_reference_after_a_varied_filter_matches_eager(nanoaod):
    from graphed.awkward import gnano
    from graphed.systematics import universe

    events, eager = nanoaod
    events = gnano.events(events, is_data=False)
    jets = events.Jet
    scales = {"nominal": 1.0, "jes_up": 1.5, "jes_down": 0.5}
    events = graphed.vary(
        events,
        "jes",
        collections={
            "Jet": {
                tag: gak.with_field(jets, jets.pt * scales[f"jes_{tag}"], "pt")
                for tag in ("up", "down")
            }
        },
    )

    def matched_gen(events, xp, scale=1.0):
        # the filter keeps a different subset of events in each universe
        busy = events[xp.sum(events.Jet.pt * scale, axis=1) > 150]
        return busy.Jet.matched_gen.pt

    varied = matched_gen(events, gak)
    for label, scale in scales.items():
        plan = _crossref_plan(events, lambda events, xp: universe(varied, label))
        got = SequentialRunner().run(plan).value
        assert _equal(got, reduce_to_lists([matched_gen(eager, ak, scale)])), label


def _in_two_steps(tests_directory):
    path = os.path.join(tests_directory, "samples", "nano_dy.root")
    files = {path: {"object_path": "Events", "steps": [[0, 20], [20, 40]]}}
    return NanoEventsFactory.from_root(
        files, schemaclass=NanoAODSchema, mode="graphed"
    ).events()


@pytest.mark.parametrize(
    "analysis",
    [
        lambda events, xp: events.GenPart.parent.pdgId,
        lambda events, xp: _busy(events).GenPart.parent.pdgId,
    ],
    ids=["unfiltered", "filtered"],
)
def test_materialize_resolves_a_cross_reference_in_every_partition(
    tests_directory, nanoaod, analysis
):
    events = _in_two_steps(tests_directory)
    _, eager = nanoaod
    got = events.session.materialize(analysis(events, gak))
    assert _equal(ak.to_list(got), ak.to_list(analysis(eager, ak)))


def test_a_sample_spanning_partitions_refuses_a_cross_reference(
    tests_directory, nanoaod
):
    events = _in_two_steps(tests_directory)
    _, eager = nanoaod
    parents = events.GenPart.parent.pdgId
    got = graphed.materialize(parents, entries=20)
    assert _equal(ak.to_list(got), ak.to_list(eager[:20].GenPart.parent.pdgId))
    with pytest.raises(ValueError, match="span 2 partitions"):
        graphed.materialize(parents, entries=30)


@pytest.mark.parametrize(
    "misaligned",
    [
        lambda events: events.Jet.pt + _busy(events).Jet.pt,
        lambda events: events.Jet.delta_r(_busy(events).Jet),
    ],
    ids=["elementwise", "method"],
)
def test_other_ops_on_a_filtered_and_an_unfiltered_array_still_refuse(
    nanoaod, misaligned
):
    events, _ = nanoaod
    plan = _crossref_plan(events, lambda events, xp: misaligned(events))
    with pytest.raises(graphed.errors.StageError, match="different row sets"):
        SequentialRunner().run(plan)


def test_pickled_plan_runs_in_a_fresh_interpreter(nanoaod, tmp_path):
    events, eager = nanoaod
    plan = graphed.aggregate_plan(
        events.Muon.matched_jet.pt,
        reduce=reduce_to_lists,
        combine=combine_lists,
        empty=no_lists,
        steps_per_file=2,
    )
    blob = tmp_path / "plan.pkl"
    blob.write_bytes(pickle.dumps(plan))
    env = dict(os.environ)
    # this module holds the plan's reduce/combine/empty, so the worker must be able to import it
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [os.path.dirname(__file__), env.get("PYTHONPATH")])
    )
    worker = subprocess.run(
        [
            sys.executable,
            "-c",
            "import pickle, sys;"
            "from graphed.core.execution import SequentialRunner;"
            "print(SequentialRunner().run("
            "pickle.load(open(sys.argv[1], 'rb'))).value[0])",
            str(blob),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert worker.returncode == 0, worker.stderr
    assert _equal(
        eval(worker.stdout), ak.to_list(eager.Muon.matched_jet.pt)  # noqa: S307
    )


# ---- refusals ---------------------------------------------------------------------------------
def test_refuses_arguments_that_belong_to_the_plan(tests_directory):
    path = os.path.join(tests_directory, "samples", "nano_dy.root")
    with pytest.raises(NotImplementedError, match=r"aggregate_plan\(.*steps_per_file"):
        _factory(path, NanoAODSchema, "graphed", steps_per_file=2)
    for bound in ({"entry_start": 1}, {"entry_stop": 5}):
        with pytest.raises(NotImplementedError, match=r"steps"):
            _factory(path, NanoAODSchema, "graphed", **bound)
    with pytest.raises(
        NotImplementedError, match=r"graphed\.checkpoint\.run_resumable"
    ):
        _factory(
            path,
            NanoAODSchema,
            "graphed",
            uproot_options={"allow_read_errors_with_report": True},
        )


def test_admits_the_report_option_switched_off(tests_directory):
    path = os.path.join(tests_directory, "samples", "nano_dy.root")
    factory = _factory(
        path,
        NanoAODSchema,
        "graphed",
        uproot_options={"allow_read_errors_with_report": False},
    )
    assert isinstance(factory.events(), graphed.Array)


def _abs_delta_eta(a, b):
    return abs(a.eta - b.eta)


@pytest.mark.parametrize(
    "analysis",
    [
        lambda events: events.Jet.metric_table(events.Muon, metric=_abs_delta_eta),
        lambda events: events.Muon.nearest(events.Jet, metric=_abs_delta_eta).pt,
        lambda events: events.Muon.nearest(events.Jet, 1, _abs_delta_eta).pt,
        lambda events: events.Muon.nearest(
            events.Jet, metric=_abs_delta_eta, threshold=0.5, return_metric=True
        )[1],
    ],
    ids=["metric_table", "nearest", "nearest_positional", "nearest_metric"],
)
def test_a_custom_metric_runs_the_dask_arm(nanoaod, analysis):
    events, eager = nanoaod
    recorded = analysis(events)
    assert isinstance(recorded, graphed.Array)
    assert_same(events.session.materialize(recorded), analysis(eager))


def test_refuses_user_callables_and_coffea_systematics(nanoaod):
    events, _eager = nanoaod
    with pytest.raises(NotImplementedError, match=r"callable"):
        events.Muon.boost(lambda a: a)
    with pytest.raises(NotImplementedError, match=r"graphed\.vary"):
        events.Muon.add_systematic(
            "pt_scale", "UpDownSystematic", "pt", lambda x: x * 1.01
        )
    with pytest.raises(NotImplementedError, match=r"graphed\.vary"):
        events.Muon._ensure_systematics()


def test_maybe_map_partitions_records_on_a_graphed_array(nanoaod):
    from coffea.util import maybe_map_partitions

    def func(pt, cut):
        return ak.sum(ak.where(pt > cut, pt, 0.0), axis=-1)

    events, eager = nanoaod
    recorded = maybe_map_partitions(func, events.Muon.pt, cut=25.0, label="sum")
    assert isinstance(recorded, graphed.Array)
    assert_same(events.session.materialize(recorded), func(eager.Muon.pt, 25.0))


def test_maybe_map_partitions_binds_a_graphed_keyword_and_honours_meta(nanoaod):
    from coffea.util import maybe_map_partitions

    def func(pt, cut):
        assert ak.backend(pt) != "typetracer"
        return ak.sum(ak.where(pt > cut, pt, 0.0), axis=-1)

    events, eager = nanoaod
    meta = ak.Array(ak.Array([0.0]).layout.to_typetracer(forget_length=True))
    recorded = maybe_map_partitions(
        func, events.Muon.pt, cut=events.MET.pt * 0.5, meta=meta, label="sum"
    )
    assert isinstance(recorded, graphed.Array)
    assert_same(
        events.session.materialize(recorded), func(eager.Muon.pt, eager.MET.pt * 0.5)
    )


def test_a_plan_over_a_mapped_closure_round_trips_through_pickle(nanoaod):
    from coffea.util import maybe_map_partitions

    scale = 0.5

    def func(pt, cut):
        return ak.sum(ak.where(pt > cut * scale, pt, 0.0), axis=-1)

    events, eager = nanoaod
    recorded = maybe_map_partitions(func, events.Muon.pt, cut=events.MET.pt)
    plan = graphed.aggregate_plan(
        recorded, reduce=reduce_to_lists, combine=combine_lists, empty=no_lists
    )
    got = SequentialRunner().run(pickle.loads(pickle.dumps(plan))).value
    assert _equal(got, reduce_to_lists([func(eager.Muon.pt, eager.MET.pt)]))


@pytest.mark.parametrize("path", ["Muon", "Muon.pt", "Jet.btagDeepB", "run"])
def test_a_deferred_field_carries_its_branch_doc(nanoaod, path):
    events, eager = nanoaod
    for name in path.split("."):
        events, eager = getattr(events, name), getattr(eager, name)
    assert events.__doc__ == eager.__doc__
    assert type(events).__doc__.startswith("The deferred NanoEvents surface")


@pytest.mark.parametrize("steps_per_file", [1, 2])
def test_parquet_plan_matches_eager(tests_directory, steps_per_file):
    path = os.path.join(tests_directory, "samples", "nano_dy.parquet")
    events = NanoEventsFactory.from_parquet(path, mode="graphed").events()
    eager = NanoEventsFactory.from_parquet(path, mode="eager").events()
    assert_same(
        events.session.materialize(events.Muon.matched_gen.pt),
        eager.Muon.matched_gen.pt,
    )
    plan = graphed.aggregate_plan(
        *(analysis(events, gak) for analysis in NANOAOD_ANALYSES),
        reduce=reduce_to_lists,
        combine=combine_lists,
        empty=no_lists,
        steps_per_file=steps_per_file,
    )
    assert len(plan.tasks) == steps_per_file
    expected = reduce_to_lists([analysis(eager, ak) for analysis in NANOAOD_ANALYSES])
    for analysis, got, want in zip(
        NANOAOD_ANALYSES, SequentialRunner().run(plan).value, expected
    ):
        assert _equal(got, want), analysis.__name__


def test_parquet_plan_reads_only_the_touched_columns(tests_directory, monkeypatch):
    from coffea.nanoevents.mapping.parquet import TrivialParquetOpener

    read = TrivialParquetOpener.UprootLikeShim.read
    columns = set()

    def spy(self, name):
        columns.add(name)
        return read(self, name)

    path = os.path.join(tests_directory, "samples", "nano_dy.parquet")
    events = NanoEventsFactory.from_parquet(path, mode="graphed").events()
    monkeypatch.setattr(TrivialParquetOpener.UprootLikeShim, "read", spy)
    plan = graphed.aggregate_plan(
        gak.sum(events.Muon.pt[events.Muon.eta > 0], axis=None),
        reduce=lambda values: float(values[0]),
        combine=lambda a, b: a + b,
        empty=lambda: 0.0,
    )
    SequentialRunner().run(plan)
    assert columns == {"nMuon", "Muon_pt", "Muon_eta"}


@pytest.mark.parametrize("reader", ["root", "parquet"])
def test_base_schema_matches_eager(tests_directory, reader):
    def factory(mode):
        path = os.path.join(tests_directory, "samples", f"nano_dy.{reader}")
        if reader == "root":
            return NanoEventsFactory.from_root(
                {path: "Events"}, schemaclass=BaseSchema, mode=mode
            )
        return NanoEventsFactory.from_parquet(path, schemaclass=BaseSchema, mode=mode)

    events, eager = factory("graphed").events(), factory("eager").events()
    assert_same(
        events.session.materialize(gak.sum(events.Muon_pt, axis=1) + events.nJet),
        ak.sum(eager.Muon_pt, axis=1) + eager.nJet,
    )


def test_parquet_refuses_entry_bounds_and_uncapable_schemas(tests_directory):
    path = os.path.join(tests_directory, "samples", "nano_dy.parquet")
    with pytest.raises(NotImplementedError, match="steps_per_file"):
        NanoEventsFactory.from_parquet(path, mode="graphed", entry_stop=10)
    with pytest.raises(NotImplementedError, match="__graphed_capable__"):
        NanoEventsFactory.from_parquet(
            path, mode="graphed", schemaclass=_UserNanoAODSchema
        )
    with open(path, "rb") as handle, pytest.raises(TypeError, match="by path"):
        NanoEventsFactory.from_parquet(handle, mode="graphed")
    events = NanoEventsFactory.from_parquet(pathlib.Path(path), mode="graphed")
    assert isinstance(events.events(), graphed.Array)


class _UserNanoAODSchema(NanoAODSchema):
    """A user subclass: it inherits the flag but does not declare it, so it is not admitted."""


def _auto_schema(
    base_form,
):  # pragma: no cover - never reached, the mode refuses it first
    return NanoAODSchema(base_form)


@pytest.mark.parametrize(
    "schemaclass",
    [_UserNanoAODSchema, "auto", _auto_schema],
    ids=["user_subclass", "auto_string", "function"],
)
def test_refuses_schemas_that_do_not_declare_themselves(tests_directory, schemaclass):
    path = os.path.join(tests_directory, "samples", "nano_dy.root")
    with pytest.raises(NotImplementedError, match="__graphed_capable__"):
        _factory(path, schemaclass, "graphed")


@pytest.mark.parametrize(
    "schemaclass",
    [BaseSchema, NanoAODSchema, PFNanoAODSchema, ScoutingNanoAODSchema],
    ids=["base", "nanoaod", "pfnano", "scouting"],
)
def test_admitted_schemas_declare_the_flag_in_their_own_body(schemaclass):
    assert vars(schemaclass).get("__graphed_capable__") is True


# ---- controls: nothing that worked before changes ---------------------------------------------
@pytest.mark.parametrize("mode", ["eager", "virtual", "dask"])
def test_other_modes_are_unchanged(tests_directory, mode):
    if mode == "dask":
        pytest.importorskip("dask_awkward")
    path = os.path.join(tests_directory, "samples", "nano_dy.root")
    events = _factory(path, NanoAODSchema, mode).events()
    eager = _factory(path, NanoAODSchema, "eager").events()
    meta = events._meta if mode == "dask" else events
    assert meta.layout.form == eager.layout.form
    pt = events.Muon.pt
    assert_same(pt.compute() if mode == "dask" else pt, eager.Muon.pt)


def test_dask_cross_references_are_unchanged(tests_directory):
    pytest.importorskip("dask_awkward")
    path = os.path.join(tests_directory, "samples", "nano_dy.root")
    events = _factory(path, NanoAODSchema, "dask").events()
    eager = _factory(path, NanoAODSchema, "eager").events()
    assert_same(events.Muon.matched_jet.pt.compute(), eager.Muon.matched_jet.pt)
