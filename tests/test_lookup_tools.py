import contextlib
import os

import awkward as ak
import pytest

try:
    import dask

    def _dask_cfg(opt):
        return dask.config.set({"awkward.optimization.enabled": opt})

except ImportError:

    def _dask_cfg(opt):
        return contextlib.nullcontext()


from dummy_distributions import dummy_jagged_eta_pt

from coffea import lookup_tools
from coffea.lookup_tools.json_converters import convert_histo_json_file
from coffea.nanoevents import NanoEventsFactory
from coffea.util import numpy as np

# From make_expected_lookup.py
_testSF2d_expected_output = np.array(
    [
        0.90780139,
        0.82748538,
        0.86332178,
        0.86332178,
        0.97981155,
        0.79701495,
        0.88245934,
        0.82857144,
        0.91884059,
        0.97466666,
        0.94072163,
        1.00775194,
        0.82748538,
        1.00775194,
        0.97203946,
        0.98199672,
        0.80655736,
        0.90893763,
        0.88245934,
        0.79701495,
        0.82748538,
        0.82857144,
        0.91884059,
        0.90893763,
        0.97520661,
        0.97520661,
        0.82748538,
        0.91884059,
        0.97203946,
        0.88245934,
        0.79701495,
        0.9458763,
        1.00775194,
        0.80655736,
        1.00775194,
        1.00775194,
        0.98976982,
        0.98976982,
        0.86332178,
        0.94072163,
        0.80655736,
        0.98976982,
        0.96638656,
        0.9458763,
        0.90893763,
        0.9529984,
        0.9458763,
        0.9529984,
        0.80655736,
        0.80655736,
        0.80655736,
        0.98976982,
        0.97466666,
        0.98199672,
        0.86332178,
        1.03286386,
        0.94072163,
        1.03398061,
        0.82857144,
        0.80655736,
        1.00775194,
        0.80655736,
    ]
)


def test_extractor_exceptions():
    extractor = lookup_tools.extractor()

    # test comments
    extractor.add_weight_sets(["#testSF2d asdfgh tests/samples/testSF2d.histo.root"])

    # test malformed statement
    try:
        extractor.add_weight_sets(
            ["testSF2d testSF2d asdfgh tests/samples/testSF2d.histo.root"]
        )
    except Exception as e:
        assert (
            e.args[0]
            == '"testSF2d testSF2d asdfgh tests/samples/testSF2d.histo.root" not formatted as "<local name> <name> <weights file>"'
        )

    # test non-existent file entry
    try:
        extractor.add_weight_sets(["testSF2d asdfgh tests/samples/testSF2d.histo.root"])
    except Exception as e:
        assert (
            e.args[0]
            == 'Weights named "asdfgh" not in tests/samples/testSF2d.histo.root!'
        )

    # test unfinalized evaluator
    try:
        extractor.add_weight_sets(
            ["testSF2d scalefactors_Tight_Electron tests/samples/testSF2d.histo.root"]
        )
        extractor.make_evaluator()
    except Exception as e:
        assert e.args[0] == "Cannot make an evaluator from unfinalized extractor!"


def test_evaluator_exceptions():
    extractor = lookup_tools.extractor()
    extractor.add_weight_sets(
        ["testSF2d scalefactors_Tight_Electron tests/samples/testSF2d.histo.root"]
    )

    counts, test_eta, test_pt = dummy_jagged_eta_pt()
    # test_eta_jagged = ak.unflatten(test_eta, counts)
    test_pt_jagged = ak.unflatten(test_pt, counts)

    extractor.finalize()
    evaluator = extractor.make_evaluator()

    try:
        evaluator["testSF2d"](test_pt_jagged, test_eta)
    except Exception as e:
        assert isinstance(e, TypeError)


def test_evaluate_noimpl():
    from coffea.lookup_tools.lookup_base import lookup_base

    try:
        lookup_base()._evaluate()
    except NotImplementedError:
        pass


@pytest.mark.parametrize("optimization_enabled", [True, False])
def test_correctionlib(optimization_enabled):
    dak = pytest.importorskip("dask_awkward")
    with _dask_cfg(optimization_enabled):
        extractor = lookup_tools.extractor()
        extractor.add_weight_sets(["* * tests/samples/testSF2d.corr.json.gz"])

        extractor.finalize()

        evaluator = extractor.make_evaluator()

        counts, test_eta, test_pt = dummy_jagged_eta_pt()

        test_out = evaluator["scalefactors_Tight_Electron"](test_eta, test_pt)

        # print it
        print(evaluator["scalefactors_Tight_Electron"])

        # test structured eval
        test_eta_jagged = ak.unflatten(test_eta, counts)
        test_pt_jagged = ak.unflatten(test_pt, counts)
        test_out_jagged = evaluator["scalefactors_Tight_Electron"](
            test_eta_jagged, test_pt_jagged
        )

        # test lazy eval
        test_eta_dak = dak.from_awkward(test_eta_jagged, 1)
        test_pt_dak = dak.from_awkward(test_pt_jagged, 1)
        test_out_dak = evaluator["scalefactors_Tight_Electron"](
            test_eta_dak, test_pt_dak, dask_label="scalefactors_Tight_Electron"
        )

        print(test_out_dak)

        assert ak.all(ak.num(test_out_jagged) == counts)
        assert ak.all(ak.flatten(test_out_jagged) == test_out)
        assert ak.all(ak.flatten(test_out_dak.compute()) == test_out)

        print(test_out)

        diff = np.abs(test_out - _testSF2d_expected_output)
        print("Max diff: %.16f" % diff.max())
        print("Median diff: %.16f" % np.median(diff))
        print(
            "Diff over threshold rate: %.1f %%"
            % (100 * (diff >= 1.0e-8).sum() / diff.size)
        )
        assert (diff < 1.0e-8).all()


@pytest.mark.parametrize("optimization_enabled", [True, False])
def test_root_scalefactors(optimization_enabled):
    dak = pytest.importorskip("dask_awkward")
    with _dask_cfg(optimization_enabled):
        extractor = lookup_tools.extractor()
        extractor.add_weight_sets(
            ["testSF2d scalefactors_Tight_Electron tests/samples/testSF2d.histo.root"]
        )

        extractor.finalize(reduce_list=["testSF2d"])

        evaluator = extractor.make_evaluator()

        counts, test_eta, test_pt = dummy_jagged_eta_pt()

        # test flat eval
        test_out = evaluator["testSF2d"](test_eta, test_pt)

        # print it
        print(evaluator["testSF2d"])

        # test structured eval
        test_eta_jagged = ak.unflatten(test_eta, counts)
        test_pt_jagged = ak.unflatten(test_pt, counts)
        test_out_jagged = evaluator["testSF2d"](test_eta_jagged, test_pt_jagged)

        # test lazy eval
        test_eta_dak = dak.from_awkward(test_eta_jagged, 1)
        test_pt_dak = dak.from_awkward(test_pt_jagged, 1)
        test_out_dak = evaluator["testSF2d"](
            test_eta_dak, test_pt_dak, dask_label="testSF2d"
        )

        print(test_out_dak)

        assert ak.all(ak.num(test_out_jagged) == counts)
        assert ak.all(ak.flatten(test_out_jagged) == test_out)
        assert ak.all(ak.flatten(test_out_dak.compute()) == test_out)

        print(test_out)

        diff = np.abs(test_out - _testSF2d_expected_output)
        print("Max diff: %.16f" % diff.max())
        print("Median diff: %.16f" % np.median(diff))
        print(
            "Diff over threshold rate: %.1f %%"
            % (100 * (diff >= 1.0e-8).sum() / diff.size)
        )
        assert (diff < 1.0e-8).all()


def test_histo_json_scalefactors():
    extractor = lookup_tools.extractor()
    extractor.add_weight_sets(["testJson * tests/samples/EIDISO_WH_out.histo.json"])
    extractor.finalize()

    evaluator = extractor.make_evaluator()

    counts, test_eta, test_pt = dummy_jagged_eta_pt()

    sf_out = evaluator["testJsonEIDISO_WH/eta_pt_ratio_value"](test_eta, test_pt)
    sf_err_out = evaluator["testJsonEIDISO_WH/eta_pt_ratio_error"](test_eta, test_pt)
    print(sf_out)
    print(sf_err_out)


def test_histo_json_scalefactors_multi():
    # dirA/histA has {value, error}, dirB/histB has {value, weight}
    out = convert_histo_json_file("tests/samples/multihist_WH_out.histo.json")
    keys = {name for (name, _kind) in out.keys()}
    assert keys == {
        "dirA/histA_value",
        "dirA/histA_error",
        "dirB/histB_value",
        "dirB/histB_weight",
    }

    assert list(out[("dirA/histA_value", "dense_lookup")][0]) == [1.0, 2.0]
    assert list(out[("dirA/histA_error", "dense_lookup")][0]) == [
        pytest.approx(0.1),
        pytest.approx(0.2),
    ]
    assert list(out[("dirB/histB_value", "dense_lookup")][0]) == [5.0, 6.0]
    assert list(out[("dirB/histB_weight", "dense_lookup")][0]) == [9.0, 8.0]

    extractor = lookup_tools.extractor()
    extractor.add_weight_sets(["testMulti * tests/samples/multihist_WH_out.histo.json"])
    extractor.finalize()
    evaluator = extractor.make_evaluator()

    x = ak.Array([0.5, 1.5])
    assert list(evaluator["testMultidirA/histA_value"](x)) == [1.0, 2.0]
    assert list(evaluator["testMultidirB/histB_weight"](x)) == [9.0, 8.0]


def test_histo_json_scalefactors_multi_subset():
    # the last histogram's value names are a subset of an earlier one's
    out = convert_histo_json_file("tests/samples/multihist_subset_WH_out.histo.json")
    assert {name for (name, _kind) in out.keys()} == {
        "dirA/histA_value",
        "dirA/histA_error",
        "dirB/histB_value",
    }


def test_jec_txt_scalefactors():
    extractor = lookup_tools.extractor()
    extractor.add_weight_sets(
        [
            "testJEC * tests/samples/Fall17_17Nov2017_V32_MC_L2Relative_AK4PFPuppi.jec.txt",
            "* * tests/samples/Summer16_07Aug2017_V11_L1fix_MC_L2Relative_AK4PFchs.jec.txt.gz",
            "* * tests/samples/Fall17_17Nov2017_V32_MC_Uncertainty_AK4PFPuppi.junc.txt",
            "* * tests/samples/Autumn18_V8_MC_UncertaintySources_AK4PFchs.junc.txt",
            "* * tests/samples/Spring16_25nsV10_MC_SF_AK4PFPuppi.jersf.txt",
            "* * tests/samples/Autumn18_V7b_MC_SF_AK8PFchs.jersf.txt.gz",
            "* * tests/samples/Fall17_17Nov2017_V32_MC_L2Relative_AK4Calo.jec.txt.gz",
            "* * tests/samples/Fall17_17Nov2017_V32_MC_L1JPTOffset_AK4JPT.jec.txt.gz",
            "* * tests/samples/Fall17_17Nov2017B_V32_DATA_L2Relative_AK4Calo.txt.gz",
            "* * tests/samples/Autumn18_V7b_DATA_SF_AK4PF.jersf.txt",
            "* * tests/samples/Autumn18_RunC_V19_DATA_L2Relative_AK8PFchs.jec.txt.gz",
            "* * tests/samples/Autumn18_RunA_V19_DATA_L2Relative_AK4Calo.jec.txt",
            "* * tests/samples/Winter14_V8_MC_L5Flavor_AK5Calo.txt",
        ]
    )
    extractor.finalize()

    evaluator = extractor.make_evaluator()

    counts, test_eta, test_pt = dummy_jagged_eta_pt()

    # test structured eval
    test_eta_jagged = ak.unflatten(test_eta, counts)
    test_pt_jagged = ak.unflatten(test_pt, counts)

    jec_out = evaluator["testJECFall17_17Nov2017_V32_MC_L2Relative_AK4PFPuppi"](
        test_eta, test_pt
    )
    jec_out_jagged = evaluator["testJECFall17_17Nov2017_V32_MC_L2Relative_AK4PFPuppi"](
        test_eta_jagged, test_pt_jagged
    )

    print(evaluator["testJECFall17_17Nov2017_V32_MC_L2Relative_AK4PFPuppi"])

    jec_out = evaluator["Summer16_07Aug2017_V11_L1fix_MC_L2Relative_AK4PFchs"](
        test_eta, test_pt
    )
    jec_out_jagged = evaluator["Summer16_07Aug2017_V11_L1fix_MC_L2Relative_AK4PFchs"](
        test_eta_jagged, test_pt_jagged
    )
    print(jec_out)
    print(jec_out_jagged)
    print(evaluator["Summer16_07Aug2017_V11_L1fix_MC_L2Relative_AK4PFchs"])

    jersf_out = evaluator["Spring16_25nsV10_MC_SF_AK4PFPuppi"](test_eta, test_pt)
    jersf_out_jagged = evaluator["Spring16_25nsV10_MC_SF_AK4PFPuppi"](
        test_eta_jagged, test_pt_jagged
    )
    print(jersf_out)
    print(jersf_out_jagged)

    # single jet jersf lookup test:
    single_jersf_out_1d = evaluator["Spring16_25nsV10_MC_SF_AK4PFPuppi"](
        np.array([1.4]), np.array([44.0])
    )
    single_jersf_out_0d = evaluator["Spring16_25nsV10_MC_SF_AK4PFPuppi"](
        np.array(1.4), np.array(44.0)
    )
    truth_out = np.array([[1.084, 1.095, 1.073]], dtype=np.float32)
    assert np.all(single_jersf_out_1d == truth_out)
    assert np.all(single_jersf_out_0d == truth_out)

    print(evaluator["Spring16_25nsV10_MC_SF_AK4PFPuppi"])

    junc_out = evaluator["Fall17_17Nov2017_V32_MC_Uncertainty_AK4PFPuppi"](
        test_eta, test_pt
    )
    junc_out_jagged = evaluator["Fall17_17Nov2017_V32_MC_Uncertainty_AK4PFPuppi"](
        test_eta_jagged, test_pt_jagged
    )
    print(junc_out)
    print(junc_out_jagged)
    print(evaluator["Fall17_17Nov2017_V32_MC_Uncertainty_AK4PFPuppi"])

    assert (
        "Autumn18_V8_MC_UncertaintySources_AK4PFchs_AbsoluteScale" in evaluator.keys()
    )
    junc_out = evaluator["Autumn18_V8_MC_UncertaintySources_AK4PFchs_AbsoluteScale"](
        test_eta, test_pt
    )
    junc_out_jagged = evaluator[
        "Autumn18_V8_MC_UncertaintySources_AK4PFchs_AbsoluteScale"
    ](test_eta_jagged, test_pt_jagged)
    print(junc_out)
    print(junc_out_jagged)
    print(evaluator["Autumn18_V8_MC_UncertaintySources_AK4PFchs_AbsoluteScale"])


def test_jec_txt_effareas():
    extractor = lookup_tools.extractor()
    extractor.add_weight_sets(["* * tests/samples/photon_id.ea.txt"])
    extractor.finalize()

    evaluator = extractor.make_evaluator()

    counts, test_eta, test_pt = dummy_jagged_eta_pt()

    ch_out = evaluator["photon_id_EA_CHad"](test_eta)
    print(ch_out)
    print(evaluator["photon_id_EA_CHad"])

    nh_out = evaluator["photon_id_EA_NHad"](test_eta)
    print(nh_out)
    print(evaluator["photon_id_EA_NHad"])

    ph_out = evaluator["photon_id_EA_Pho"](test_eta)
    print(ph_out)
    print(evaluator["photon_id_EA_Pho"])


def test_effective_area_2d_unsupported():
    from coffea.lookup_tools.txt_converters import convert_effective_area_file

    wrapped = convert_effective_area_file("tests/samples/photon_id.ea.txt")
    values, dims = wrapped[("photon_id_EA_Pho", "dense_lookup")]
    assert np.allclose(dims, [0.0, 1.0, 1.479, 2.0, 2.2, 2.3, 2.4, 2.5])
    assert np.allclose(values, [0.1210, 0.1107, 0.0699, 0.1056, 0.1457, 0.1719, 0.1998])

    with pytest.raises(NotImplementedError):
        convert_effective_area_file("tests/samples/photon_id_2d.ea.txt")


def test_pileup_json_wildcard():
    ext = lookup_tools.extractor()
    ext.add_weight_sets(["* * tests/samples/testpu.pileup.json"])
    ext.finalize()
    ev = ext.make_evaluator()
    out = ev["pileup"](np.array([2]), np.array([1]))
    assert list(out) == [12.0]


def test_pileup_json_named_no_nametable_corruption():
    ext = lookup_tools.extractor()
    ext.add_weight_sets(
        [
            "photon_id_EA_Pho photon_id_EA_Pho tests/samples/photon_id.ea.txt",
            "pu pileup tests/samples/testpu.pileup.json",
        ]
    )
    ext.finalize()
    ev = ext.make_evaluator()
    out = ev["pu"](np.array([1, 1, 2]), np.array([1, 2, 1]))
    assert list(out) == [25.0, 30.0, 12.0]


def test_doublecrystalball_large_m():
    from coffea.lookup_tools.doublecrystalball import doublecrystalball

    args = (1.0, 1.0, 150.0, 150.0)
    # reference values from numerical integration of the density
    assert doublecrystalball.ppf([0.05, 0.5, 0.95], *args) == pytest.approx(
        [-2.443054045, 0.0, 2.443054045], abs=1e-8
    )
    assert doublecrystalball.pdf(2.0, *args) == pytest.approx(0.07634290684)
    assert doublecrystalball.cdf(-2.443054045, *args) == pytest.approx(0.05)


def test_rochester(tests_directory):
    dak = pytest.importorskip("dask_awkward")
    rochester_data = lookup_tools.txt_converters.convert_rochester_file(
        f"{tests_directory}/samples/RoccoR2018.txt.gz", loaduncs=True
    )
    rochester = lookup_tools.rochester_lookup.rochester_lookup(rochester_data)

    # to test 1-to-1 agreement with official Rochester requires loading C++ files
    # instead, preload the correct scales in the sample directory
    # the script tests/samples/rochester/build_rochester.py produces these
    official_data_k = np.load(f"{tests_directory}/samples/nano_dimuon_rochester.npy")
    official_data_err = np.load(
        f"{tests_directory}/samples/nano_dimuon_rochester_err.npy"
    )
    official_mc_k = np.load(f"{tests_directory}/samples/nano_dy_rochester.npy")
    official_mc_err = np.load(f"{tests_directory}/samples/nano_dy_rochester_err.npy")
    mc_rand = np.load(f"{tests_directory}/samples/nano_dy_rochester_rand.npy")

    # test against nanoaod
    events = NanoEventsFactory.from_root(
        {os.path.abspath(f"{tests_directory}/samples/nano_dimuon.root"): "Events"},
        mode="dask",
    ).events()

    data_k = rochester.kScaleDT(
        events.Muon.charge, events.Muon.pt, events.Muon.eta, events.Muon.phi
    )
    data_k = ak.flatten(data_k).compute().to_numpy()
    assert all(np.isclose(data_k, official_data_k))
    data_err = rochester.kScaleDTerror(
        events.Muon.charge, events.Muon.pt, events.Muon.eta, events.Muon.phi
    )
    data_err = ak.flatten(data_err).compute().to_numpy()
    assert all(np.isclose(data_err, official_data_err, atol=1e-8))

    # test against mc
    events = NanoEventsFactory.from_root(
        {os.path.abspath(f"{tests_directory}/samples/nano_dy.root"): "Events"},
        mode="dask",
    ).events()

    hasgen = ~np.isnan(ak.fill_none(events.Muon.matched_gen.pt, np.nan))
    mc_rand = ak.unflatten(dak.from_awkward(ak.Array(mc_rand), 1), ak.num(hasgen))
    mc_kspread = rochester.kSpreadMC(
        events.Muon.charge[hasgen],
        events.Muon.pt[hasgen],
        events.Muon.eta[hasgen],
        events.Muon.phi[hasgen],
        events.Muon.matched_gen.pt[hasgen],
    )
    mc_ksmear = rochester.kSmearMC(
        events.Muon.charge[~hasgen],
        events.Muon.pt[~hasgen],
        events.Muon.eta[~hasgen],
        events.Muon.phi[~hasgen],
        events.Muon.nTrackerLayers[~hasgen],
        mc_rand[~hasgen],
    )
    mc_k = ak.flatten(ak.ones_like(events.Muon.pt)).compute().to_numpy()
    hasgen_flat = ak.flatten(hasgen).compute().to_numpy()
    mc_k[hasgen_flat] = ak.flatten(mc_kspread).compute().to_numpy()
    mc_k[~hasgen_flat] = ak.flatten(mc_ksmear).compute().to_numpy()
    assert all(np.isclose(mc_k, official_mc_k))

    mc_errspread = rochester.kSpreadMCerror(
        events.Muon.charge[hasgen],
        events.Muon.pt[hasgen],
        events.Muon.eta[hasgen],
        events.Muon.phi[hasgen],
        events.Muon.matched_gen.pt[hasgen],
    )
    mc_errsmear = rochester.kSmearMCerror(
        events.Muon.charge[~hasgen],
        events.Muon.pt[~hasgen],
        events.Muon.eta[~hasgen],
        events.Muon.phi[~hasgen],
        events.Muon.nTrackerLayers[~hasgen],
        mc_rand[~hasgen],
    )
    mc_err = ak.flatten(ak.ones_like(events.Muon.pt)).compute().to_numpy()
    mc_err[hasgen_flat] = ak.flatten(mc_errspread).compute().to_numpy()
    mc_err[~hasgen_flat] = ak.flatten(mc_errsmear).compute().to_numpy()
    assert all(np.isclose(mc_err, official_mc_err, atol=1e-8))


def test_dense_lookup():
    import numpy

    from coffea.lookup_tools.dense_lookup import dense_lookup

    a = ak.Array([[0.1, 0.2], [0.3]])
    lookup = dense_lookup(
        numpy.ones(shape=(3, 4)), (numpy.linspace(0, 1, 4), numpy.linspace(0, 1, 5))
    )

    with pytest.raises(ValueError):
        print(lookup(ak.Array([])))

    assert ak.to_list(lookup(ak.Array([]), ak.Array([]))) == []
    assert lookup(0.1, 0.3) == 1.0
    assert numpy.all(lookup(0.1, numpy.array([0.3, 0.5])) == numpy.array([1.0, 1.0]))
    assert ak.to_list(lookup(a, a)) == [[1.0, 1.0], [1.0]]


def test_dense_mapped_lookup_missing_bin():
    from coffea.lookup_tools.dense_mapped_lookup import dense_mapped_lookup

    lookup = dense_mapped_lookup(
        axes=(np.array([0.0, 1.0, 2.0]),),
        mapping=np.array([0, -1]),
        formulas=np.array(["2.0", "9.5"]),
        feval_dim=0,
    )
    values = np.array([0.5, 1.5])
    with pytest.raises(ValueError, match="No correction was available"):
        lookup(values)
    assert np.all(lookup(values, ignore_missing=True) == np.array([2.0, 1.0]))


def test_549(tests_directory):
    import awkward as ak

    from coffea.lookup_tools import extractor

    ext = extractor()
    f_in = f"{tests_directory}/samples/SFttbar_2016_ele_pt.root"
    ext.add_weight_sets(["ele_pt histo_eff_data %s" % f_in])
    ext.finalize()
    evaluator = ext.make_evaluator()

    evaluator["ele_pt"](
        ak.Array([[45]]),
    )


def test_554(tests_directory):
    import uproot

    from coffea.lookup_tools.root_converters import convert_histo_root_file

    f_in = f"{tests_directory}/samples/PR554_SkipReadOnlyDirectory.root"
    rf = uproot.open(f_in)

    # check that input file contains uproot.ReadOnlyDirectory
    assert any(isinstance(v, uproot.ReadOnlyDirectory) for v in rf.values())
    # check that we can do the conversion now and get histograms out of uproot.ReadOnlyDirectories
    out = convert_histo_root_file(f_in)
    assert out
    # check that output does not contain any Directory-like keys
    rfkeys = {k.rsplit(";")[0] for k in rf.keys()}
    assert all(
        not isinstance(rf[k], uproot.ReadOnlyDirectory)
        for k, _ in out.keys()
        if k in rfkeys
    )


def test_root_scalefactors_graphed():
    graphed = pytest.importorskip("graphed")
    from graphed.awkward import AwkwardBackend, from_awkward

    extractor = lookup_tools.extractor()
    extractor.add_weight_sets(
        ["testSF2d scalefactors_Tight_Electron tests/samples/testSF2d.histo.root"]
    )
    extractor.finalize(reduce_list=["testSF2d"])
    evaluator = extractor.make_evaluator()

    counts, test_eta, test_pt = dummy_jagged_eta_pt()
    jets = ak.zip(
        {"eta": ak.unflatten(test_eta, counts), "pt": ak.unflatten(test_pt, counts)}
    )
    session = graphed.Session(AwkwardBackend())
    deferred = from_awkward(session, "jets", jets)

    out = evaluator["testSF2d"](deferred.eta, deferred.pt)
    assert isinstance(out, graphed.Array)
    assert session.materialize(out).to_list() == (
        evaluator["testSF2d"](jets.eta, jets.pt).to_list()
    )

    varied = graphed.vary(deferred.pt, "scale", up=deferred.pt * 1.5)
    out = evaluator["testSF2d"](deferred.eta, varied)
    assert graphed.labels(out) == ("nominal", "scale_up")
    for label, pt in (("nominal", jets.pt), ("scale_up", jets.pt * 1.5)):
        got = session.materialize(graphed.universe(out, label)).to_list()
        assert got == evaluator["testSF2d"](jets.eta, pt).to_list(), label


def test_rochester_graphed(tests_directory):
    pytest.importorskip("graphed")
    rochester_data = lookup_tools.txt_converters.convert_rochester_file(
        f"{tests_directory}/samples/RoccoR2018.txt.gz", loaduncs=True
    )
    rochester = lookup_tools.rochester_lookup.rochester_lookup(rochester_data)
    path = {os.path.abspath(f"{tests_directory}/samples/nano_dy.root"): "Events"}
    deferred = NanoEventsFactory.from_root(path, mode="graphed").events()
    eager = NanoEventsFactory.from_root(path, mode="eager").events()

    def corrections(muon):
        u = muon.pt % 1.0
        return {
            "scale": rochester.kScaleDT(muon.charge, muon.pt, muon.eta, muon.phi),
            "spread": rochester.kSpreadMC(
                muon.charge, muon.pt, muon.eta, muon.phi, muon.pt * 1.01
            ),
            "smear": rochester.kSmearMC(
                muon.charge, muon.pt, muon.eta, muon.phi, muon.nTrackerLayers, u
            ),
        }

    got, want = corrections(deferred.Muon), corrections(eager.Muon)
    for key in want:
        assert deferred.session.materialize(got[key]).to_list() == want[key].to_list()
