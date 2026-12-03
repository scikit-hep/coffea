from __future__ import print_function

import pytest
import cachetools
import awkward as ak
from coffea.util import numpy as np

import time
import pyinstrument

from dummy_distributions import dummy_jagged_eta_pt


def jetmet_evaluator():
    from coffea.lookup_tools import extractor

    extract = extractor()

    extract.add_weight_sets(
        [
            "* * tests/samples/Summer16_23Sep2016V3_MC_L1FastJet_AK4PFPuppi.jec.txt.gz",
            "* * tests/samples/Summer16_23Sep2016V3_MC_L2L3Residual_AK4PFPuppi.jec.txt.gz",
            "* * tests/samples/Summer16_23Sep2016V3_MC_L2Relative_AK4PFPuppi.jec.txt.gz",
            "* * tests/samples/Summer16_23Sep2016V3_MC_L3Absolute_AK4PFPuppi.jec.txt.gz",
            "* * tests/samples/Summer16_23Sep2016V3_MC_UncertaintySources_AK4PFPuppi.junc.txt.gz",
            "* * tests/samples/Summer16_23Sep2016V3_MC_Uncertainty_AK4PFPuppi.junc.txt.gz",
            "* * tests/samples/Fall17_17Nov2017_V6_MC_UncertaintySources_AK4PFchs.junc.txt.gz",
            "* * tests/samples/RegroupedV2_Fall17_17Nov2017_V32_MC_UncertaintySources_AK4PFchs.junc.txt.gz",
            "* * tests/samples/Regrouped_Fall17_17Nov2017_V32_MC_UncertaintySources_AK4PFchs.junc.txt",
            "* * tests/samples/Spring16_25nsV10_MC_PtResolution_AK4PFPuppi.jr.txt.gz",
            "* * tests/samples/Summer23Prompt23_RunCv1234_JRV1_MC_PtResolution_AK4PFPuppi.jr.txt.gz",
            "* * tests/samples/Spring16_25nsV10_MC_SF_AK4PFPuppi.jersf.txt.gz",
            "* * tests/samples/Autumn18_V7_MC_SF_AK4PFchs.jersf.txt.gz",
        ]
    )

    extract.finalize()

    return extract.make_evaluator()


evaluator = jetmet_evaluator()


def test_factorized_jet_corrector():
    from coffea.jetmet_tools import FactorizedJetCorrector

    counts, test_eta, test_pt = dummy_jagged_eta_pt()
    test_Rho = np.full_like(test_eta, 100.0)
    test_A = np.full_like(test_eta, 5.0)

    # Check that the FactorizedJetCorrector is functional
    jec_names = [
        "Summer16_23Sep2016V3_MC_L1FastJet_AK4PFPuppi",
        "Summer16_23Sep2016V3_MC_L2Relative_AK4PFPuppi",
        "Summer16_23Sep2016V3_MC_L2L3Residual_AK4PFPuppi",
        "Summer16_23Sep2016V3_MC_L3Absolute_AK4PFPuppi",
    ]
    corrector = FactorizedJetCorrector(**{name: evaluator[name] for name in jec_names})

    print(corrector)

    pt_copy = np.copy(test_pt)

    # Check that the corrector can be evaluated for flattened arrays
    corrs = corrector.getCorrection(
        JetEta=test_eta, Rho=test_Rho, JetPt=test_pt, JetA=test_A
    )

    assert (np.abs(pt_copy - test_pt) < 1e-6).all()

    test_pt_jag = ak.unflatten(test_pt, counts)
    test_eta_jag = ak.unflatten(test_eta, counts)
    test_Rho_jag = ak.unflatten(test_Rho, counts)
    test_A_jag = ak.unflatten(test_A, counts)

    # Check that the corrector can be evaluated for jagges arrays
    corrs_jag = corrector.getCorrection(
        JetEta=test_eta_jag, Rho=test_Rho_jag, JetPt=test_pt_jag, JetA=test_A_jag
    )

    assert ak.all(np.abs(pt_copy - ak.flatten(test_pt_jag)) < 1e-6)
    assert ak.all(np.abs(corrs - ak.flatten(corrs_jag)) < 1e-6)

    # Check that the corrector returns the correct answers for each level of correction
    # Use a subset of the values so that we can check the corrections by hand
    test_pt_jag = test_pt_jag[0:3]
    test_eta_jag = test_eta_jag[0:3]
    test_Rho_jag = test_Rho_jag[0:3]
    test_A_jag = test_A_jag[0:3]
    counts = counts[0:3]
    print("Raw jet values:")
    print("pT:", test_pt_jag)
    print("eta:", test_eta_jag)
    print("Rho:", test_Rho_jag)
    print("area:", test_A_jag, "\n")

    # Start by checking the L1 corrections
    corrs_L1_jag_ref = ak.full_like(test_pt_jag, 1.0)
    corrector = FactorizedJetCorrector(
        **{name: evaluator[name] for name in jec_names[0:1]}
    )
    corrs_L1_jag = corrector.getCorrection(
        JetEta=test_eta_jag, Rho=test_Rho_jag, JetPt=test_pt_jag, JetA=test_A_jag
    )
    print("Reference L1 corrections:", corrs_L1_jag_ref)
    print("Calculated L1 corrections:", corrs_L1_jag)
    assert ak.all(
        np.abs(ak.flatten(corrs_L1_jag_ref) - ak.flatten(corrs_L1_jag)) < 1e-6
    )

    # Apply the L1 corrections and save the result
    test_ptL1_jag = test_pt_jag * corrs_L1_jag
    print("L1 corrected pT values:", test_ptL1_jag, "\n")
    assert ak.all(np.abs(ak.flatten(test_pt_jag) - ak.flatten(test_ptL1_jag)) < 1e-6)

    # Check the L2 corrections on a subset of jets
    # Look up the parameters for the L2 corrections by hand and calculate the corrections
    # [(1.37906,35.8534,-0.00829227,7.96644e-05,5.18988e-06),
    #  (1.38034,17.9841,-0.00729638,-0.000127141,5.70889e-05),
    #  (1.74466,18.6372,-0.0367036,0.00310864,-0.000277062),
    #  (1.4759,24.8882,-0.0155333,0.0020836,-0.000198039),
    #  (1.14606,36.4215,-0.00174801,-1.76393e-05,1.91863e-06),
    #  (0.999657,4.02981,1.06597,-0.619679,-0.0494)],
    # [(1.54524,23.9023,-0.0162807,0.000665243,-4.66608e-06),
    #  (1.48431,8.68725,0.00642424,0.0252104,-0.0335696)]])
    corrs_L2_jag_ref = ak.unflatten(
        np.array(
            [
                1.37038741364,
                1.37710384514,
                1.65148641108,
                1.46840446827,
                1.1328319784,
                1.0,
                1.50762056349,
                1.48719866989,
            ]
        ),
        counts,
    )
    corrector = FactorizedJetCorrector(
        **{name: evaluator[name] for name in jec_names[1:2]}
    )
    corrs_L2_jag = corrector.getCorrection(JetEta=test_eta_jag, JetPt=test_pt_jag)
    print("Reference L2 corrections:", corrs_L2_jag_ref.tolist())
    print("Calculated L2 corrections:", corrs_L2_jag.tolist())
    assert ak.all(
        np.abs(ak.flatten(corrs_L2_jag_ref) - ak.flatten(corrs_L2_jag)) < 1e-6
    )

    # Apply the L2 corrections and save the result
    test_ptL1L2_jag = test_ptL1_jag * corrs_L2_jag
    print("L1L2 corrected pT values:", test_ptL1L2_jag, "\n")

    # Apply the L3 corrections and save the result
    corrs_L3_jag = ak.full_like(test_pt_jag, 1.0)
    test_ptL1L2L3_jag = test_ptL1L2_jag * corrs_L3_jag
    print("L1L2L3 corrected pT values:", test_ptL1L2L3_jag, "\n")

    # Check that the corrections can be chained together
    corrs_L1L2L3_jag_ref = ak.unflatten(
        np.array(
            [
                1.37038741364,
                1.37710384514,
                1.65148641108,
                1.46840446827,
                1.1328319784,
                1.0,
                1.50762056349,
                1.48719866989,
            ]
        ),
        counts,
    )
    corrector = FactorizedJetCorrector(
        **{name: evaluator[name] for name in (jec_names[0:2] + jec_names[3:])}
    )
    corrs_L1L2L3_jag = corrector.getCorrection(
        JetEta=test_eta_jag, Rho=test_Rho_jag, JetPt=test_pt_jag, JetA=test_A_jag
    )
    print("Reference L1L2L3 corrections:", corrs_L1L2L3_jag_ref)
    print("Calculated L1L2L3 corrections:", corrs_L1L2L3_jag)
    assert ak.all(
        np.abs(ak.flatten(corrs_L1L2L3_jag_ref) - ak.flatten(corrs_L1L2L3_jag)) < 1e-6
    )

    # Apply the L1L2L3 corrections and save the result
    test_ptL1L2L3chain_jag = test_pt_jag * corrs_L1L2L3_jag
    print("Chained L1L2L3 corrected pT values:", test_ptL1L2L3chain_jag, "\n")
    assert ak.all(
        np.abs(ak.flatten(test_ptL1L2L3_jag) - ak.flatten(test_ptL1L2L3chain_jag))
        < 1e-6
    )


def test_jet_resolution():
    from coffea.jetmet_tools import JetResolution

    counts, test_eta, test_pt = dummy_jagged_eta_pt()
    test_Rho = np.full_like(test_eta, 10.0)

    test_pt_jag = ak.unflatten(test_pt, counts)
    test_eta_jag = ak.unflatten(test_eta, counts)
    test_Rho_jag = ak.unflatten(test_Rho, counts)

    jer_names = ["Spring16_25nsV10_MC_PtResolution_AK4PFPuppi"]
    reso = JetResolution(**{name: evaluator[name] for name in jer_names})

    check2023_names = ["Summer23Prompt23_RunCv1234_JRV1_MC_PtResolution_AK4PFPuppi"]
    _ = JetResolution(**{name: evaluator[name] for name in check2023_names})

    print(reso)

    resos = reso.getResolution(JetEta=test_eta, Rho=test_Rho, JetPt=test_pt)
    resos_jag = reso.getResolution(
        JetEta=test_eta_jag, Rho=test_Rho_jag, JetPt=test_pt_jag
    )
    assert ak.all(np.abs(resos - ak.flatten(resos_jag)) < 1e-6)

    test_pt_jag = test_pt_jag[0:3]
    test_eta_jag = test_eta_jag[0:3]
    test_Rho_jag = test_Rho_jag[0:3]
    test_Rho_jag = ak.concatenate(
        [test_Rho_jag[:-1], [ak.concatenate([test_Rho_jag[-1, :-1], 100.0])]]
    )
    counts = counts[0:3]
    print("Raw jet values:")
    print("pT:", test_pt_jag)
    print("eta:", test_eta_jag)
    print("Rho:", test_Rho_jag, "\n")

    resos_jag_ref = ak.unflatten(
        np.array(
            [
                0.21974642,
                0.32421591,
                0.33702479,
                0.27420327,
                0.13940689,
                0.48134521,
                0.26564994,
                1.0,
            ]
        ),
        counts,
    )
    resos_jag = reso.getResolution(
        JetEta=test_eta_jag, Rho=test_Rho_jag, JetPt=test_pt_jag
    )
    print("Reference Resolution (jagged):", resos_jag_ref)
    print("Resolution (jagged):", resos_jag)
    # NB: 5e-4 tolerance was agreed upon by lgray and aperloff, if the differences get bigger over time
    #     we need to agree upon how these numbers are evaluated (double/float conversion is kinda random)
    assert ak.all(np.abs(ak.flatten(resos_jag_ref) - ak.flatten(resos_jag)) < 5e-4)


def test_jet_correction_uncertainty():
    from coffea.jetmet_tools import JetCorrectionUncertainty

    counts, test_eta, test_pt = dummy_jagged_eta_pt()

    test_pt_jag = ak.unflatten(test_pt, counts)
    test_eta_jag = ak.unflatten(test_eta, counts)

    junc_names = ["Summer16_23Sep2016V3_MC_Uncertainty_AK4PFPuppi"]
    junc = JetCorrectionUncertainty(**{name: evaluator[name] for name in junc_names})

    print(junc)

    juncs = junc.getUncertainty(JetEta=test_eta, JetPt=test_pt)

    juncs_jag = list(junc.getUncertainty(JetEta=test_eta_jag, JetPt=test_pt_jag))

    for i, (level, corrs) in enumerate(juncs):
        assert corrs.shape[0] == test_eta.shape[0]
        assert ak.all(corrs == ak.flatten(juncs_jag[i][1]))

    test_pt_jag = test_pt_jag[0:3]
    test_eta_jag = test_eta_jag[0:3]
    counts = counts[0:3]
    print("Raw jet values:")
    print("pT:", test_pt_jag.tolist())
    print("eta:", test_eta_jag.tolist(), "\n")

    juncs_jag_ref = ak.unflatten(
        np.array(
            [
                [1.053504214, 0.946495786],
                [1.033343349, 0.966656651],
                [1.065159157, 0.934840843],
                [1.033140127, 0.966859873],
                [1.016858652, 0.983141348],
                [1.130199999, 0.869800001],
                [1.039968468, 0.960031532],
                [1.033100002, 0.966899998],
            ]
        ),
        counts,
    )
    juncs_jag = list(junc.getUncertainty(JetEta=test_eta_jag, JetPt=test_pt_jag))

    for i, (level, corrs) in enumerate(juncs_jag):
        print("Index:", i)
        print("Correction level:", level)
        print("Reference Uncertainties (jagged):", juncs_jag_ref)
        print("Uncertainties (jagged):", corrs)
        assert ak.all(np.abs(ak.flatten(juncs_jag_ref) - ak.flatten(corrs)) < 1e-6)


def test_jet_correction_uncertainty_sources():
    from coffea.jetmet_tools import JetCorrectionUncertainty

    counts, test_eta, test_pt = dummy_jagged_eta_pt()

    test_pt_jag = ak.unflatten(test_pt, counts)
    test_eta_jag = ak.unflatten(test_eta, counts)

    junc_names = []
    levels = []
    for name in dir(evaluator):
        if "Summer16_23Sep2016V3_MC_UncertaintySources_AK4PFPuppi" in name:
            junc_names.append(name)
            levels.append(name.split("_")[-1])
        # test for underscore in dataera
        if "Fall17_17Nov2017_V6_MC_UncertaintySources_AK4PFchs_AbsoluteFlavMap" in name:
            junc_names.append(name)
            levels.append(name.split("_")[-1])
    junc = JetCorrectionUncertainty(**{name: evaluator[name] for name in junc_names})

    print(junc)

    juncs = junc.getUncertainty(JetEta=test_eta, JetPt=test_pt)

    juncs_jag = list(junc.getUncertainty(JetEta=test_eta_jag, JetPt=test_pt_jag))

    for i, (level, corrs) in enumerate(juncs):
        assert level in levels
        assert corrs.shape[0] == test_eta.shape[0]
        assert ak.all(corrs == ak.flatten(juncs_jag[i][1]))

    test_pt_jag = test_pt_jag[0:3]
    test_eta_jag = test_eta_jag[0:3]
    counts = counts[0:3]
    print("Raw jet values:")
    print("pT:", test_pt_jag.tolist())
    print("eta:", test_eta_jag.tolist(), "\n")

    juncs_jag_ref = ak.unflatten(
        np.array(
            [
                [1.053504214, 0.946495786],
                [1.033343349, 0.966656651],
                [1.065159157, 0.934840843],
                [1.033140127, 0.966859873],
                [1.016858652, 0.983141348],
                [1.130199999, 0.869800001],
                [1.039968468, 0.960031532],
                [1.033100002, 0.966899998],
            ]
        ),
        counts,
    )
    juncs_jag = list(junc.getUncertainty(JetEta=test_eta_jag, JetPt=test_pt_jag))
    for i, (level, corrs) in enumerate(juncs_jag):
        if level != "Total":
            continue
        print("Index:", i)
        print("Correction level:", level)
        print("Reference Uncertainties (jagged):", juncs_jag_ref)
        print("Uncertainties (jagged):", corrs, "\n")
        assert ak.all(np.abs(ak.flatten(juncs_jag_ref) - ak.flatten(corrs)) < 1e-6)


def test_jet_correction_regrouped_uncertainty_sources():
    from coffea.jetmet_tools import JetCorrectionUncertainty

    counts, test_eta, test_pt = dummy_jagged_eta_pt()

    test_pt_jag = ak.unflatten(test_pt, counts)
    test_eta_jag = ak.unflatten(test_eta, counts)

    junc_names = []
    levels = []
    for name in dir(evaluator):
        if "Regrouped_Fall17_17Nov2017_V32_MC_UncertaintySources_AK4PFchs" in name:
            junc_names.append(name)
            if len(name.split("_")) == 9:
                levels.append("_".join(name.split("_")[-2:]))
            else:
                levels.append(name.split("_")[-1])
    junc = JetCorrectionUncertainty(**{name: evaluator[name] for name in junc_names})

    print(junc)

    juncs_jag = list(junc.getUncertainty(JetEta=test_eta_jag, JetPt=test_pt_jag))

    for i, tpl in enumerate(list(junc.getUncertainty(JetEta=test_eta, JetPt=test_pt))):
        assert tpl[0] in levels
        assert tpl[1].shape[0] == test_eta.shape[0]
        assert ak.all(tpl[1] == ak.flatten(juncs_jag[i][1]))

    test_pt_jag = test_pt_jag[0:3]
    test_eta_jag = test_eta_jag[0:3]
    counts = counts[0:3]
    print("Raw jet values:")
    print("pT:", test_pt_jag.tolist())
    print("eta:", test_eta_jag.tolist(), "\n")

    juncs_jag_ref = ak.unflatten(
        np.array(
            [
                [1.119159088, 0.880840912],
                [1.027003404, 0.972996596],
                [1.135201275, 0.864798725],
                [1.039665259, 0.960334741],
                [1.015064503, 0.984935497],
                [1.149900004, 0.850099996],
                [1.079960600, 0.920039400],
                [1.041200001, 0.958799999],
            ]
        ),
        counts,
    )
    juncs_jag = list(junc.getUncertainty(JetEta=test_eta_jag, JetPt=test_pt_jag))
    for i, (level, corrs) in enumerate(juncs_jag):
        if level != "Total":
            continue
        print("Index:", i)
        print("Correction level:", level)
        print("Reference Uncertainties (jagged):", juncs_jag_ref)
        print("Uncertainties (jagged):", corrs, "\n")
        assert ak.all(np.abs(ak.flatten(juncs_jag_ref) - ak.flatten(corrs)) < 1e-6)


def test_jet_resolution_sf():
    from coffea.jetmet_tools import JetResolutionScaleFactor

    counts, test_eta, test_pt = dummy_jagged_eta_pt()

    test_pt_jag = ak.unflatten(test_pt, counts)
    test_eta_jag = ak.unflatten(test_eta, counts)

    jersf_names = ["Spring16_25nsV10_MC_SF_AK4PFPuppi"]
    resosf = JetResolutionScaleFactor(**{name: evaluator[name] for name in jersf_names})

    print(resosf)

    # 0-jet compatibility
    assert resosf.getScaleFactor(JetEta=test_eta[:0]).shape == (0, 3)

    resosfs = resosf.getScaleFactor(JetEta=test_eta)
    resosfs_jag = resosf.getScaleFactor(JetEta=test_eta_jag)
    assert ak.all(resosfs == ak.flatten(resosfs_jag))

    test_pt_jag = test_pt_jag[0:3]
    test_eta_jag = test_eta_jag[0:3]
    counts = counts[0:3]
    print("Raw jet values:")
    print("pT:", test_pt_jag)
    print("eta:", test_eta_jag, "\n")

    resosfs_jag_ref = ak.unflatten(
        np.array(
            [
                [1.857, 1.928, 1.786],
                [1.084, 1.095, 1.073],
                [1.364, 1.403, 1.325],
                [1.177, 1.218, 1.136],
                [1.138, 1.151, 1.125],
                [1.364, 1.403, 1.325],
                [1.177, 1.218, 1.136],
                [1.082, 1.117, 1.047],
            ]
        ),
        counts,
    )
    resosfs_jag = resosf.getScaleFactor(JetEta=test_eta_jag)
    print("Reference Resolution SF (jagged):", resosfs_jag_ref)
    print("Resolution SF (jagged):", resosfs_jag)
    assert ak.all(np.abs(ak.flatten(resosfs_jag_ref) - ak.flatten(resosfs_jag)) < 1e-6)


def test_jet_resolution_sf_2d():
    from coffea.jetmet_tools import JetResolutionScaleFactor

    counts, test_eta, test_pt = dummy_jagged_eta_pt()

    test_pt_jag = ak.unflatten(test_pt, counts)
    test_eta_jag = ak.unflatten(test_eta, counts)

    resosf = JetResolutionScaleFactor(
        **{name: evaluator[name] for name in ["Autumn18_V7_MC_SF_AK4PFchs"]}
    )

    print(resosf)

    # 0-jet compatibility
    assert resosf.getScaleFactor(JetPt=test_pt[:0], JetEta=test_eta[:0]).shape == (0, 3)

    resosfs = resosf.getScaleFactor(JetPt=test_pt, JetEta=test_eta)
    resosfs_jag = resosf.getScaleFactor(JetPt=test_pt_jag, JetEta=test_eta_jag)
    assert ak.all(resosfs == ak.flatten(resosfs_jag))

    test_pt_jag = test_pt_jag[0:3]
    test_eta_jag = test_eta_jag[0:3]
    counts = counts[0:3]
    print("Raw jet values:")
    print("pT:", test_pt_jag)
    print("eta:", test_eta_jag, "\n")

    resosfs_jag_ref = ak.unflatten(
        np.array(
            [
                [1.11904, 1.31904, 1.0],
                [1.1432, 1.2093, 1.0771],
                [1.16633, 1.36633, 1.0],
                [1.17642, 1.37642, 1.0],
                [1.1808, 1.1977, 1.1640],
                [1.15965, 1.35965, 1.0],
                [1.17661, 1.37661, 1.0],
                [1.1175, 1.1571, 1.0778],
            ]
        ),
        counts,
    )
    resosfs_jag = resosf.getScaleFactor(JetPt=test_pt_jag, JetEta=test_eta_jag)
    print("Reference Resolution SF (jagged):", resosfs_jag_ref)
    print("Resolution SF (jagged):", resosfs_jag)
    assert ak.all(np.abs(ak.flatten(resosfs_jag_ref) - ak.flatten(resosfs_jag)) < 1e-6)


def test_corrected_jets_factory():
    import os
    from coffea.jetmet_tools import CorrectedJetsFactory, CorrectedMETFactory, JECStack

    events = None
    from coffea.nanoevents import NanoEventsFactory

    factory = NanoEventsFactory.from_root(os.path.abspath("tests/samples/nano_dy.root"))
    events = factory.events()

    jec_stack_names = [
        "Summer16_23Sep2016V3_MC_L1FastJet_AK4PFPuppi",
        "Summer16_23Sep2016V3_MC_L2Relative_AK4PFPuppi",
        "Summer16_23Sep2016V3_MC_L2L3Residual_AK4PFPuppi",
        "Summer16_23Sep2016V3_MC_L3Absolute_AK4PFPuppi",
        "Spring16_25nsV10_MC_PtResolution_AK4PFPuppi",
        "Spring16_25nsV10_MC_SF_AK4PFPuppi",
    ]
    for key in evaluator.keys():
        if "Summer16_23Sep2016V3_MC_UncertaintySources_AK4PFPuppi" in key:
            jec_stack_names.append(key)

    jec_inputs = {name: evaluator[name] for name in jec_stack_names}
    jec_stack = JECStack(jec_inputs)

    name_map = jec_stack.blank_name_map
    name_map["JetPt"] = "pt"
    name_map["JetMass"] = "mass"
    name_map["JetEta"] = "eta"
    name_map["JetA"] = "area"

    jets = events.Jet

    jets["pt_raw"] = (1 - jets["rawFactor"]) * jets["pt"]
    jets["mass_raw"] = (1 - jets["rawFactor"]) * jets["mass"]
    jets["pt_gen"] = ak.values_astype(ak.fill_none(jets.matched_gen.pt, 0), np.float32)
    jets["Rho"] = ak.broadcast_arrays(events.fixedGridRhoFastjetAll, jets.pt)[0]
    name_map["ptGenJet"] = "pt_gen"
    name_map["ptRaw"] = "pt_raw"
    name_map["massRaw"] = "mass_raw"
    name_map["Rho"] = "Rho"

    jec_cache = cachetools.Cache(np.inf)

    print(name_map)

    tic = time.time()
    jet_factory = CorrectedJetsFactory(name_map, jec_stack)
    toc = time.time()

    print("setup corrected jets time =", toc - tic)

    tic = time.time()
    prof = pyinstrument.Profiler()
    prof.start()
    corrected_jets = jet_factory.build(jets, lazy_cache=jec_cache)
    prof.stop()
    toc = time.time()

    print("corrected_jets build time =", toc - tic)

    print(prof.output_text(unicode=True, color=True, show_all=True))

    tic = time.time()
    print("Generated jet pt:", corrected_jets.pt_gen)
    print("Original jet pt:", corrected_jets.pt_orig)
    print("Raw jet pt:", jets.pt_raw)
    print("Corrected jet pt:", corrected_jets.pt)
    print("Original jet mass:", corrected_jets.mass_orig)
    print("Raw jet mass:", jets["mass_raw"])
    print("Corrected jet mass:", corrected_jets.mass)
    print("jet eta:", jets.eta)
    for unc in jet_factory.uncertainties():
        print(unc)
        print(corrected_jets[unc].up.pt)
        print(corrected_jets[unc].down.pt)
    toc = time.time()

    print("build all jet variations =", toc - tic)

    # Test that the corrections were applied correctly
    from coffea.jetmet_tools import (
        FactorizedJetCorrector,
        JetResolution,
        JetResolutionScaleFactor,
    )

    scalar_form = ak.without_parameters(jets["pt_raw"]).layout.form
    corrector = FactorizedJetCorrector(
        **{name: evaluator[name] for name in jec_stack_names[0:4]}
    )
    corrs = corrector.getCorrection(
        JetEta=jets["eta"], Rho=jets["Rho"], JetPt=jets["pt_raw"], JetA=jets["area"]
    )
    reso = JetResolution(**{name: evaluator[name] for name in jec_stack_names[4:5]})
    jets["jet_energy_resolution"] = reso.getResolution(
        JetEta=jets["eta"],
        Rho=jets["Rho"],
        JetPt=jets["pt_raw"],
        form=scalar_form,
        lazy_cache=jec_cache,
    )
    resosf = JetResolutionScaleFactor(
        **{name: evaluator[name] for name in jec_stack_names[5:6]}
    )
    jets["jet_energy_resolution_scale_factor"] = resosf.getScaleFactor(
        JetEta=jets["eta"], lazy_cache=jec_cache
    )

    # Filter out the non-deterministic (no gen pt) jets
    def smear_factor(jetPt, pt_gen, jersf):
        return (
            ak.full_like(jetPt, 1.0)
            + (jersf[:, 0] - ak.full_like(jetPt, 1.0)) * (jetPt - pt_gen) / jetPt
        )

    test_gen_pt = ak.concatenate(
        [corrected_jets.pt_gen[0, :-2], corrected_jets.pt_gen[-1, :-1]]
    )
    test_raw_pt = ak.concatenate([jets.pt_raw[0, :-2], jets.pt_raw[-1, :-1]])
    test_pt = ak.concatenate([corrected_jets.pt[0, :-2], corrected_jets.pt[-1, :-1]])
    test_eta = ak.concatenate([jets.eta[0, :-2], jets.eta[-1, :-1]])
    test_jer = ak.concatenate(
        [jets.jet_energy_resolution[0, :-2], jets.jet_energy_resolution[-1, :-1]]
    )
    test_jer_sf = ak.concatenate(
        [
            jets.jet_energy_resolution_scale_factor[0, :-2],
            jets.jet_energy_resolution_scale_factor[-1, :-1],
        ]
    )
    test_jec = ak.concatenate([corrs[0, :-2], corrs[-1, :-1]])
    test_corrected_pt = ak.concatenate(
        [corrected_jets.pt[0, :-2], corrected_jets.pt[-1, :-1]]
    )
    test_corr_pt = test_raw_pt * test_jec
    test_pt_smear_corr = test_corr_pt * smear_factor(
        test_corr_pt, test_gen_pt, test_jer_sf
    )

    # Print the results of the "by-hand" calculations and confirm that the values match the expected values
    print("\nConfirm the CorrectedJetsFactory values:")
    print("Jet pt (gen)", test_gen_pt.tolist())
    print("Jet pt (raw)", test_raw_pt.tolist())
    print("Jet pt (nano):", test_pt.tolist())
    print("Jet eta:", test_eta.tolist())
    print("Jet energy resolution:", test_jer.tolist())
    print("Jet energy resolution sf:", test_jer_sf.tolist())
    print("Jet energy correction:", test_jec.tolist())
    print("Corrected jet pt (ref)", test_corr_pt.tolist())
    print("Corrected & smeared jet pt (ref):", test_pt_smear_corr.tolist())
    print("Corrected & smeared jet pt:", test_corrected_pt.tolist(), "\n")
    assert ak.all(np.abs(test_pt_smear_corr - test_corrected_pt) < 1e-6)

    name_map["METpt"] = "pt"
    name_map["METphi"] = "phi"
    name_map["JetPhi"] = "phi"
    name_map["UnClusteredEnergyDeltaX"] = "MetUnclustEnUpDeltaX"
    name_map["UnClusteredEnergyDeltaY"] = "MetUnclustEnUpDeltaY"
    assert name_map["JetPt"] + "_orig" in corrected_jets.fields
    assert name_map["JetPt"] + "_orig" in corrected_jets.JES_AbsoluteStat.up.fields
    assert name_map["JetPt"] + "_orig" in corrected_jets.JER.up.fields

    tic = time.time()
    met_factory = CorrectedMETFactory(name_map)
    toc = time.time()

    print("setup corrected MET time =", toc - tic)

    met = events.MET
    tic = time.time()
    # prof = pyinstrument.Profiler()
    # prof.start()
    corrected_met = met_factory.build(met, corrected_jets, lazy_cache=jec_cache)
    # prof.stop()
    toc = time.time()

    # print(prof.output_text(unicode=True, color=True, show_all=True))

    print("corrected_met build time =", toc - tic)

    tic = time.time()
    print(corrected_met.pt_orig)
    print(corrected_met.pt)
    prof = pyinstrument.Profiler()
    prof.start()
    for unc in jet_factory.uncertainties() + met_factory.uncertainties():
        print(unc)
        print(corrected_met[unc].up.pt)
        print(corrected_met[unc].down.pt)
    prof.stop()
    toc = time.time()

    print("build all met variations =", toc - tic)

    print(prof.output_text(unicode=True, color=True, show_all=True))


def test_factory_lifecycle():
    import os
    from coffea.jetmet_tools import CorrectedJetsFactory, CorrectedMETFactory, JECStack
    from coffea.nanoevents import NanoEventsFactory

    jec_stack_names = [
        "Summer16_23Sep2016V3_MC_L1FastJet_AK4PFPuppi",
        "Summer16_23Sep2016V3_MC_L2Relative_AK4PFPuppi",
        "Summer16_23Sep2016V3_MC_L2L3Residual_AK4PFPuppi",
        "Summer16_23Sep2016V3_MC_L3Absolute_AK4PFPuppi",
        "Spring16_25nsV10_MC_PtResolution_AK4PFPuppi",
        "Spring16_25nsV10_MC_SF_AK4PFPuppi",
        "Summer16_23Sep2016V3_MC_UncertaintySources_AK4PFPuppi_AbsoluteStat",
    ]

    jec_stack = JECStack({name: evaluator[name] for name in jec_stack_names})
    name_map = jec_stack.blank_name_map
    name_map["JetPt"] = "pt"
    name_map["JetMass"] = "mass"
    name_map["JetEta"] = "eta"
    name_map["JetA"] = "area"
    name_map["ptGenJet"] = "pt_gen"
    name_map["ptRaw"] = "pt_raw"
    name_map["massRaw"] = "mass_raw"
    name_map["Rho"] = "Rho"
    name_map["METpt"] = "pt"
    name_map["METphi"] = "phi"
    name_map["JetPhi"] = "phi"
    name_map["UnClusteredEnergyDeltaX"] = "MetUnclustEnUpDeltaX"
    name_map["UnClusteredEnergyDeltaY"] = "MetUnclustEnUpDeltaY"
    jet_factory = CorrectedJetsFactory(name_map, jec_stack)
    met_factory = CorrectedMETFactory(name_map)

    from coffea.nanoevents.mapping import ArrayLifecycleMapping
    import weakref
    import threading

    array_log = ArrayLifecycleMapping()
    jec_finalized = threading.Event()  # just using this as a flag object

    def run():
        events = NanoEventsFactory.from_root(
            os.path.abspath("tests/samples/nano_dy.root"),
            persistent_cache=array_log,
        ).events()
        jets = events.Jet
        met = events.MET
        jets["pt_raw"] = (1 - jets["rawFactor"]) * jets["pt"]
        jets["mass_raw"] = (1 - jets["rawFactor"]) * jets["mass"]
        jets["pt_gen"] = ak.values_astype(
            ak.fill_none(jets.matched_gen.pt, 0.0), np.float32
        )
        jets["Rho"] = ak.broadcast_arrays(events.fixedGridRhoFastjetAll, jets.pt)[0]
        jec_cache = cachetools.Cache(np.inf)
        weakref.finalize(jec_cache, jec_finalized.set)
        corrected_jets = jet_factory.build(jets, lazy_cache=jec_cache)
        corrected_met = met_factory.build(met, corrected_jets, lazy_cache=jec_cache)
        print(corrected_met.pt_orig)
        print(corrected_met.pt)
        for unc in jet_factory.uncertainties() + met_factory.uncertainties():
            print(unc, corrected_met[unc].up.pt)
            print(unc, corrected_met[unc].down.pt)
        for unc in jet_factory.uncertainties():
            print(unc, corrected_jets[unc].up.pt)
        print("Finalized:", array_log.finalized)

    run()
    import gc

    for _ in range(3):
        gc.collect()
    print("Accessed:", array_log.accessed)
    print("Finalized:", array_log.finalized)
    diff = set(array_log.accessed) - set(array_log.finalized)
    print("Diff:", diff)
    assert len(diff) == 0
    assert jec_finalized.is_set()


_JEC_ONLY_NAMES = [
    "Summer16_23Sep2016V3_MC_L1FastJet_AK4PFPuppi",
    "Summer16_23Sep2016V3_MC_L2Relative_AK4PFPuppi",
    "Summer16_23Sep2016V3_MC_L2L3Residual_AK4PFPuppi",
    "Summer16_23Sep2016V3_MC_L3Absolute_AK4PFPuppi",
]


def _jec_only_setup(with_pt_raw, with_mass_raw=None):
    """``with_mass_raw`` defaults to ``with_pt_raw``; set it to exercise the
    asymmetric cases where only one of the two raw fields is mapped."""
    from coffea.jetmet_tools import JECStack

    if with_mass_raw is None:
        with_mass_raw = with_pt_raw

    counts = np.array([2, 0, 1])
    fields = {
        "pt": ak.unflatten(np.array([50.0, 100.0, 30.0]), counts),
        "mass": ak.unflatten(np.array([10.0, 20.0, 5.0]), counts),
        "eta": ak.unflatten(np.array([0.5, -1.2, 2.0]), counts),
        "area": ak.unflatten(np.array([0.5, 0.5, 0.5]), counts),
        "Rho": ak.unflatten(np.array([15.0, 15.0, 15.0]), counts),
    }
    if with_pt_raw:
        fields["pt_raw"] = fields["pt"] * 0.95
    if with_mass_raw:
        fields["mass_raw"] = fields["mass"] * 0.95
    jets = ak.zip(fields)

    jec_stack = JECStack({name: evaluator[name] for name in _JEC_ONLY_NAMES})
    name_map = jec_stack.blank_name_map
    name_map["JetPt"] = "pt"
    name_map["JetMass"] = "mass"
    name_map["JetEta"] = "eta"
    name_map["JetA"] = "area"
    name_map["Rho"] = "Rho"
    if with_pt_raw:
        name_map["ptRaw"] = "pt_raw"
    if with_mass_raw:
        name_map["massRaw"] = "mass_raw"
    return jets, jec_stack, name_map


def _jec_only_corrections(jets, jet_pt):
    from coffea.jetmet_tools import FactorizedJetCorrector

    corrector = FactorizedJetCorrector(
        **{name: evaluator[name] for name in _JEC_ONLY_NAMES}
    )
    return corrector.getCorrection(
        JetEta=jets.eta, Rho=jets.Rho, JetPt=jet_pt, JetA=jets.area
    )


def test_corrected_jets_factory_no_raw_name_map():
    from coffea.jetmet_tools import CorrectedJetsFactory

    jets, jec_stack, name_map = _jec_only_setup(with_pt_raw=False)
    with pytest.warns(UserWarning):
        jet_factory = CorrectedJetsFactory(name_map, jec_stack)
    assert name_map["ptRaw"] is None  # caller's mapping is left alone
    assert name_map["massRaw"] is None
    assert jet_factory.name_map["ptRaw"] == "pt_raw"
    assert jet_factory.name_map["massRaw"] == "mass_raw"
    assert jet_factory.treat_pt_as_raw
    assert jet_factory.treat_mass_as_raw

    corrected_jets = jet_factory.build(jets, lazy_cache=cachetools.Cache(np.inf))

    check_corrs = _jec_only_corrections(jets, jets.pt)
    assert ak.all(np.abs(corrected_jets.pt - check_corrs * jets.pt) < 1e-6)
    assert ak.all(np.abs(corrected_jets.mass - check_corrs * jets.mass) < 1e-6)
    assert ak.all(corrected_jets.pt_raw == jets.pt)
    assert ak.all(corrected_jets.mass_raw == jets.mass)


def test_corrected_jets_factory_pt_raw_without_mass_raw():
    from coffea.jetmet_tools import CorrectedJetsFactory

    jets, jec_stack, name_map = _jec_only_setup(with_pt_raw=True, with_mass_raw=False)
    with pytest.warns(UserWarning, match="massRaw"):
        jet_factory = CorrectedJetsFactory(name_map, jec_stack)

    corrected_jets = jet_factory.build(jets, lazy_cache=cachetools.Cache(np.inf))

    check_corrs = _jec_only_corrections(jets, jets.pt_raw)
    assert ak.all(np.abs(corrected_jets.pt - check_corrs * jets.pt_raw) < 1e-6)
    assert ak.all(np.abs(corrected_jets.mass - check_corrs * jets.mass) < 1e-6)
    assert ak.all(corrected_jets.mass_raw == jets.mass)


def test_corrected_jets_factory_mass_raw_without_pt_raw():
    from coffea.jetmet_tools import CorrectedJetsFactory

    jets, jec_stack, name_map = _jec_only_setup(with_pt_raw=False, with_mass_raw=True)
    with pytest.warns(UserWarning, match="ptRaw"):
        jet_factory = CorrectedJetsFactory(name_map, jec_stack)

    corrected_jets = jet_factory.build(jets, lazy_cache=cachetools.Cache(np.inf))

    check_corrs = _jec_only_corrections(jets, jets.pt)
    assert ak.all(np.abs(corrected_jets.pt - check_corrs * jets.pt) < 1e-6)
    # the supplied raw mass must survive, not be overwritten by the reco mass
    assert ak.all(np.abs(corrected_jets.mass - check_corrs * jets.mass_raw) < 1e-6)
    assert ak.all(corrected_jets.mass_raw == jets.mass_raw)


def test_corrected_jets_factory_jer_empty():
    from coffea.jetmet_tools import CorrectedJetsFactory, JECStack

    jets, _, name_map = _jec_only_setup(with_pt_raw=True)
    jets["pt_gen"] = jets.pt
    name_map["ptGenJet"] = "pt_gen"
    jec_stack = JECStack(
        {
            name: evaluator[name]
            for name in _JEC_ONLY_NAMES
            + [
                "Spring16_25nsV10_MC_PtResolution_AK4PFPuppi",
                "Spring16_25nsV10_MC_SF_AK4PFPuppi",
            ]
        }
    )
    jet_factory = CorrectedJetsFactory(name_map, jec_stack)

    for empty in (jets[:0], jets[1:2]):
        corrected_jets = jet_factory.build(empty, lazy_cache=cachetools.Cache(np.inf))
        assert ak.num(corrected_jets.JER.up.pt, axis=0) == len(empty)
        assert ak.sum(ak.num(corrected_jets.JER.up.pt)) == 0


def test_corrected_jets_factory_does_not_mutate_input():
    from coffea.jetmet_tools import CorrectedJetsFactory

    jets, jec_stack, name_map = _jec_only_setup(with_pt_raw=True)
    with pytest.warns(UserWarning):
        jet_factory = CorrectedJetsFactory(name_map, jec_stack)

    corrected_jets = jet_factory.build(jets, lazy_cache=cachetools.Cache(np.inf))

    assert corrected_jets.layout.content.parameters.get("corrected") is True
    assert "corrected" not in jets.layout.content.parameters


def test_corrected_jets_factory_empty_record_message():
    from coffea.jetmet_tools import CorrectedJetsFactory

    _, jec_stack, name_map = _jec_only_setup(with_pt_raw=True)
    with pytest.warns(UserWarning):
        jet_factory = CorrectedJetsFactory(name_map, jec_stack)
    with pytest.raises(Exception, match="'pt'"):
        jet_factory.build(ak.Array([[{}], []]), lazy_cache=cachetools.Cache(np.inf))


def test_corrected_met_type1():
    """Test CorrectedMETFactory in Type-1 mode with L1 and L1L2L3 JEC correctors (NanoAODv15)."""
    import os
    import cachetools
    from coffea.jetmet_tools import CorrectedJetsFactory, CorrectedMETFactory, JECStack
    from coffea.nanoevents import NanoEventsFactory

    events = NanoEventsFactory.from_root(
        os.path.abspath("tests/samples/nano_tt_v15.root")
    ).events()

    # --- Build JEC stack ---
    jec_stack_names = [
        "Summer16_23Sep2016V3_MC_L1FastJet_AK4PFPuppi",
        "Summer16_23Sep2016V3_MC_L2Relative_AK4PFPuppi",
        "Summer16_23Sep2016V3_MC_L2L3Residual_AK4PFPuppi",
        "Summer16_23Sep2016V3_MC_L3Absolute_AK4PFPuppi",
        "Spring16_25nsV10_MC_PtResolution_AK4PFPuppi",
        "Spring16_25nsV10_MC_SF_AK4PFPuppi",
    ]
    for key in evaluator.keys():
        if "Summer16_23Sep2016V3_MC_UncertaintySources_AK4PFPuppi" in key:
            jec_stack_names.append(key)

    jec_inputs = {name: evaluator[name] for name in jec_stack_names}
    jec_stack = JECStack(jec_inputs)

    # --- Build name_map for CorrectedJetsFactory ---
    name_map = jec_stack.blank_name_map
    name_map["JetPt"] = "pt"
    name_map["JetMass"] = "mass"
    name_map["JetEta"] = "eta"
    name_map["JetA"] = "area"
    name_map["ptRaw"] = "pt_raw"
    name_map["massRaw"] = "mass_raw"
    name_map["Rho"] = "Rho"
    name_map["ptGenJet"] = "pt_gen"

    jets = events.Jet
    jets["pt_raw"] = (1 - jets["rawFactor"]) * jets.pt
    jets["mass_raw"] = (1 - jets["rawFactor"]) * jets.mass
    jets["pt_gen"] = ak.values_astype(ak.fill_none(jets.matched_gen.pt, 0), np.float32)
    jets["Rho"] = ak.broadcast_arrays(events.Rho.fixedGridRhoFastjetAll, jets.pt)[0]

    # --- Build corrected jets ---
    jec_cache = cachetools.Cache(np.inf)
    jet_factory = CorrectedJetsFactory(name_map, jec_stack)
    corrected_jets = jet_factory.build(jets, lazy_cache=jec_cache)

    # --- Set up MET name_map keys ---
    pfmet = events.PFMET
    uncl_delta = pfmet.sumPtUnclustered / np.sqrt(2.0)
    pfmet["MetUnclustEnUpDeltaX"] = uncl_delta
    pfmet["MetUnclustEnUpDeltaY"] = uncl_delta

    name_map["METpt"] = "pt"
    name_map["METphi"] = "phi"
    name_map["JetPhi"] = "phi"
    name_map["UnClusteredEnergyDeltaX"] = "MetUnclustEnUpDeltaX"
    name_map["UnClusteredEnergyDeltaY"] = "MetUnclustEnUpDeltaY"

    # Type-1 specific keys for Jet collection
    name_map["RawMETpt"] = "pt"
    name_map["RawMETphi"] = "phi"
    name_map["JetRawFactor"] = "rawFactor"
    name_map["JetMuonSubtrFactor"] = "muonSubtrFactor"
    name_map["JetMuonSubtrDeltaPhi"] = "muonSubtrDeltaPhi"
    name_map["JetChEmEF"] = "chEmEF"
    name_map["JetNeEmEF"] = "neEmEF"

    # Type-1 specific keys for CorrT1METJet collection
    name_map["CorrT1JetPt"] = "rawPt"
    name_map["CorrT1JetPhi"] = "phi"
    name_map["CorrT1JetEta"] = "eta"
    name_map["CorrT1JetArea"] = "area"
    name_map["CorrT1JetMuonSubtrFactor"] = "muonSubtrFactor"
    name_map["CorrT1JetMuonSubtrDeltaPhi"] = "muonSubtrDeltaPhi"
    name_map["CorrT1JetEmEF"] = "EmEF"

    # --- Build L1-only and L1L2L3 JEC correctors ---
    from coffea.jetmet_tools import FactorizedJetCorrector

    jec_L1 = FactorizedJetCorrector(
        **{
            "Summer16_23Sep2016V3_MC_L1FastJet_AK4PFPuppi": evaluator[
                "Summer16_23Sep2016V3_MC_L1FastJet_AK4PFPuppi"
            ]
        }
    )
    jec_L1L2L3 = FactorizedJetCorrector(
        **{name: evaluator[name] for name in jec_stack_names[0:4]}
    )

    # --- Build CorrectedMETFactory in Type-1 mode ---
    met_factory = CorrectedMETFactory(name_map, jec_L1L2L3=jec_L1L2L3, jec_L1=jec_L1)

    raw_met = events.RawPFMET

    # Attach Rho to CorrT1METJet for JEC evaluation
    corrt1jets = events.CorrT1METJet
    corrt1jets["Rho"] = ak.broadcast_arrays(
        events.Rho.fixedGridRhoFastjetAll, corrt1jets.rawPt
    )[0]

    corrected_met = met_factory.build(
        pfmet,
        corrected_jets,
        lazy_cache=jec_cache,
        RawMET=raw_met,
        CorrT1METJets=corrt1jets,
    )

    # --- Assertions ---
    assert "pt_orig" in ak.fields(corrected_met)
    assert "phi_orig" in ak.fields(corrected_met)

    # Corrected MET should differ from raw MET
    assert not ak.all(corrected_met.pt == corrected_met.pt_orig)
    assert not ak.all(corrected_met.phi == corrected_met.phi_orig)

    # Unclustered energy variations should be present
    assert "MET_UnclusteredEnergy" in ak.fields(corrected_met)
    assert not ak.all(
        corrected_met.MET_UnclusteredEnergy.up.pt
        == corrected_met.MET_UnclusteredEnergy.down.pt
    )

    # JES/JER variations should be present and have up/down fields
    jes_jer_fields = [
        f for f in ak.fields(corrected_met) if f.startswith(("JER", "JES"))
    ]
    assert len(jes_jer_fields) > 0, "No JES/JER variations found in corrected MET"
    for unc in jes_jer_fields:
        assert "up" in ak.fields(corrected_met[unc]), f"{unc} missing 'up'"
        assert "down" in ak.fields(corrected_met[unc]), f"{unc} missing 'down'"
    # At least some JES sources should have up != down
    n_differ = sum(
        not ak.all(corrected_met[unc].up.pt == corrected_met[unc].down.pt)
        for unc in jes_jer_fields
    )
    assert n_differ > 0, "All JES/JER variations have up == down"

    print("Type-1 corrected MET (nominal):", corrected_met.pt)
    print("Raw MET (orig):", corrected_met.pt_orig)

    # --- Test validation errors ---
    try:
        CorrectedMETFactory(name_map, jec_L1L2L3=jec_L1L2L3)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "Both jec_L1L2L3 and jec_L1" in str(e)

    met_factory_t1 = CorrectedMETFactory(name_map, jec_L1L2L3=jec_L1L2L3, jec_L1=jec_L1)
    try:
        met_factory_t1.build(pfmet, corrected_jets, lazy_cache=jec_cache)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "RawMET is required" in str(e)

    # --- Test without CorrT1METJets (should still work, just Jet contribution) ---
    corrected_met_no_corrt1 = met_factory.build(
        pfmet, corrected_jets, lazy_cache=jec_cache, RawMET=raw_met
    )
    assert "pt_orig" in ak.fields(corrected_met_no_corrt1)
    assert not ak.all(corrected_met_no_corrt1.pt == corrected_met_no_corrt1.pt_orig)

    print("\nType-1 MET test passed.")


def test_corrected_met_type1_v12():
    """Test CorrectedMETFactory Type-1 mode with NanoAODv12 (missing muonSubtrDeltaPhi, EmEF)."""
    import os
    import cachetools
    from coffea.jetmet_tools import CorrectedJetsFactory, CorrectedMETFactory, JECStack
    from coffea.nanoevents import NanoEventsFactory

    events = NanoEventsFactory.from_root(
        os.path.abspath("tests/samples/nano_tt_v12.root")
    ).events()

    # --- Build JEC stack ---
    jec_stack_names = [
        "Summer16_23Sep2016V3_MC_L1FastJet_AK4PFPuppi",
        "Summer16_23Sep2016V3_MC_L2Relative_AK4PFPuppi",
        "Summer16_23Sep2016V3_MC_L2L3Residual_AK4PFPuppi",
        "Summer16_23Sep2016V3_MC_L3Absolute_AK4PFPuppi",
        "Spring16_25nsV10_MC_PtResolution_AK4PFPuppi",
        "Spring16_25nsV10_MC_SF_AK4PFPuppi",
    ]
    for key in evaluator.keys():
        if "Summer16_23Sep2016V3_MC_UncertaintySources_AK4PFPuppi" in key:
            jec_stack_names.append(key)

    jec_inputs = {name: evaluator[name] for name in jec_stack_names}
    jec_stack = JECStack(jec_inputs)

    # --- Build name_map ---
    name_map = jec_stack.blank_name_map
    name_map["JetPt"] = "pt"
    name_map["JetMass"] = "mass"
    name_map["JetEta"] = "eta"
    name_map["JetA"] = "area"
    name_map["ptRaw"] = "pt_raw"
    name_map["massRaw"] = "mass_raw"
    name_map["Rho"] = "Rho"
    name_map["ptGenJet"] = "pt_gen"

    jets = events.Jet
    jets["pt_raw"] = (1 - jets["rawFactor"]) * jets.pt
    jets["mass_raw"] = (1 - jets["rawFactor"]) * jets.mass
    jets["pt_gen"] = ak.values_astype(ak.fill_none(jets.matched_gen.pt, 0), np.float32)
    jets["Rho"] = ak.broadcast_arrays(events.Rho.fixedGridRhoFastjetAll, jets.pt)[0]

    # NanoAODv12 lacks muonSubtrDeltaPhi — fill with zeros
    jets["muonSubtrDeltaPhi"] = ak.zeros_like(jets.phi)

    # --- Build corrected jets ---
    jec_cache = cachetools.Cache(np.inf)
    jet_factory = CorrectedJetsFactory(name_map, jec_stack)
    corrected_jets = jet_factory.build(jets, lazy_cache=jec_cache)

    # --- Set up MET name_map keys ---
    met = events.MET
    name_map["METpt"] = "pt"
    name_map["METphi"] = "phi"
    name_map["JetPhi"] = "phi"
    name_map["UnClusteredEnergyDeltaX"] = "MetUnclustEnUpDeltaX"
    name_map["UnClusteredEnergyDeltaY"] = "MetUnclustEnUpDeltaY"

    # Type-1 specific keys for Jet collection
    name_map["RawMETpt"] = "pt"
    name_map["RawMETphi"] = "phi"
    name_map["JetRawFactor"] = "rawFactor"
    name_map["JetMuonSubtrFactor"] = "muonSubtrFactor"
    name_map["JetMuonSubtrDeltaPhi"] = "muonSubtrDeltaPhi"
    name_map["JetChEmEF"] = "chEmEF"
    name_map["JetNeEmEF"] = "neEmEF"

    # Type-1 specific keys for CorrT1METJet collection
    name_map["CorrT1JetPt"] = "rawPt"
    name_map["CorrT1JetPhi"] = "phi"
    name_map["CorrT1JetEta"] = "eta"
    name_map["CorrT1JetArea"] = "area"
    name_map["CorrT1JetMuonSubtrFactor"] = "muonSubtrFactor"
    name_map["CorrT1JetMuonSubtrDeltaPhi"] = "muonSubtrDeltaPhi"
    name_map["CorrT1JetEmEF"] = "EmEF"

    # --- Build L1-only and L1L2L3 JEC correctors ---
    from coffea.jetmet_tools import FactorizedJetCorrector

    jec_L1 = FactorizedJetCorrector(
        **{
            "Summer16_23Sep2016V3_MC_L1FastJet_AK4PFPuppi": evaluator[
                "Summer16_23Sep2016V3_MC_L1FastJet_AK4PFPuppi"
            ]
        }
    )
    jec_L1L2L3 = FactorizedJetCorrector(
        **{name: evaluator[name] for name in jec_stack_names[0:4]}
    )

    # --- Build CorrectedMETFactory in Type-1 mode ---
    met_factory = CorrectedMETFactory(name_map, jec_L1L2L3=jec_L1L2L3, jec_L1=jec_L1)

    raw_met = events.RawMET

    # NanoAODv12 CorrT1METJet lacks muonSubtrDeltaPhi and EmEF — fill with zeros
    corrt1jets = events.CorrT1METJet
    corrt1jets["Rho"] = ak.broadcast_arrays(
        events.Rho.fixedGridRhoFastjetAll, corrt1jets.rawPt
    )[0]
    corrt1jets["muonSubtrDeltaPhi"] = ak.zeros_like(corrt1jets.phi)
    corrt1jets["EmEF"] = ak.zeros_like(corrt1jets.phi)

    corrected_met = met_factory.build(
        met,
        corrected_jets,
        lazy_cache=jec_cache,
        RawMET=raw_met,
        CorrT1METJets=corrt1jets,
    )

    # --- Assertions ---
    assert "pt_orig" in ak.fields(corrected_met)
    assert "phi_orig" in ak.fields(corrected_met)
    assert not ak.all(corrected_met.pt == corrected_met.pt_orig)
    assert not ak.all(corrected_met.phi == corrected_met.phi_orig)

    assert "MET_UnclusteredEnergy" in ak.fields(corrected_met)
    assert not ak.all(
        corrected_met.MET_UnclusteredEnergy.up.pt
        == corrected_met.MET_UnclusteredEnergy.down.pt
    )

    jes_jer_fields = [
        f for f in ak.fields(corrected_met) if f.startswith(("JER", "JES"))
    ]
    assert len(jes_jer_fields) > 0
    n_differ = sum(
        not ak.all(corrected_met[unc].up.pt == corrected_met[unc].down.pt)
        for unc in jes_jer_fields
    )
    assert n_differ > 0, "All JES/JER variations have up == down"

    # Also test without CorrT1METJets
    corrected_met_no_corrt1 = met_factory.build(
        met, corrected_jets, lazy_cache=jec_cache, RawMET=raw_met
    )
    assert not ak.all(corrected_met_no_corrt1.pt == corrected_met_no_corrt1.pt_orig)

    print("Type-1 corrected MET v12 (nominal):", corrected_met.pt)
    print("Raw MET v12 (orig):", corrected_met.pt_orig)
    print("\nType-1 MET v12 test passed.")


# Type-1 MET closure tests. The nano_tt_v15 sample is Run3, so Summer22 JECs
# (here as both .txt and correctionlib JSON) are the correct era and track the
# stored production MET; the Summer16 smoke tests above cannot.
_SUMMER22_TAG = "Summer22_22Sep2023_V3_MC"
_SUMMER22_JT = "AK4PFPuppi"
_SUMMER22_LEVELS = [
    f"{_SUMMER22_TAG}_L1FastJet_{_SUMMER22_JT}",
    f"{_SUMMER22_TAG}_L2Relative_{_SUMMER22_JT}",
    f"{_SUMMER22_TAG}_L2L3Residual_{_SUMMER22_JT}",
    f"{_SUMMER22_TAG}_L3Absolute_{_SUMMER22_JT}",
]


def _summer22_evaluator():
    from coffea.lookup_tools import extractor

    extract = extractor()
    extract.add_weight_sets(
        [f"* * tests/samples/{name}.jec.txt.gz" for name in _SUMMER22_LEVELS]
        + [
            "* * tests/samples/Spring16_25nsV10_MC_PtResolution_AK4PFPuppi.jr.txt.gz",
            "* * tests/samples/Spring16_25nsV10_MC_SF_AK4PFPuppi.jersf.txt.gz",
        ]
    )
    extract.finalize()
    return extract.make_evaluator()


def _build_type1_summer22_inputs():
    """Shared Summer22 setup: name_map, corrected jets, and MET collections."""
    import os
    import cachetools
    from coffea.jetmet_tools import CorrectedJetsFactory, JECStack
    from coffea.nanoevents import NanoEventsFactory

    ev = _summer22_evaluator()
    events = NanoEventsFactory.from_root(
        os.path.abspath("tests/samples/nano_tt_v15.root")
    ).events()

    jec_stack = JECStack(
        {name: ev[name] for name in _SUMMER22_LEVELS}
        | {
            "Spring16_25nsV10_MC_PtResolution_AK4PFPuppi": ev[
                "Spring16_25nsV10_MC_PtResolution_AK4PFPuppi"
            ],
            "Spring16_25nsV10_MC_SF_AK4PFPuppi": ev[
                "Spring16_25nsV10_MC_SF_AK4PFPuppi"
            ],
        }
    )
    name_map = jec_stack.blank_name_map
    name_map.update(
        {
            "JetPt": "pt",
            "JetMass": "mass",
            "JetEta": "eta",
            "JetA": "area",
            "ptRaw": "pt_raw",
            "massRaw": "mass_raw",
            "Rho": "Rho",
            "ptGenJet": "pt_gen",
        }
    )

    jets = events.Jet
    jets["pt_raw"] = (1 - jets["rawFactor"]) * jets.pt
    jets["mass_raw"] = (1 - jets["rawFactor"]) * jets.mass
    jets["pt_gen"] = ak.values_astype(ak.fill_none(jets.matched_gen.pt, 0), np.float32)
    jets["Rho"] = ak.broadcast_arrays(events.Rho.fixedGridRhoFastjetAll, jets.pt)[0]

    jec_cache = cachetools.Cache(np.inf)
    corrected_jets = CorrectedJetsFactory(name_map, jec_stack).build(
        jets, lazy_cache=jec_cache
    )

    pfmet = events.PFMET
    uncl_delta = pfmet.sumPtUnclustered / np.sqrt(2.0)
    pfmet["MetUnclustEnUpDeltaX"] = uncl_delta
    pfmet["MetUnclustEnUpDeltaY"] = uncl_delta

    name_map.update(
        {
            "METpt": "pt",
            "METphi": "phi",
            "JetPhi": "phi",
            "UnClusteredEnergyDeltaX": "MetUnclustEnUpDeltaX",
            "UnClusteredEnergyDeltaY": "MetUnclustEnUpDeltaY",
            "RawMETpt": "pt",
            "RawMETphi": "phi",
            "JetMuonSubtrFactor": "muonSubtrFactor",
            "JetMuonSubtrDeltaPhi": "muonSubtrDeltaPhi",
            "JetChEmEF": "chEmEF",
            "JetNeEmEF": "neEmEF",
            "CorrT1JetPt": "rawPt",
            "CorrT1JetPhi": "phi",
            "CorrT1JetEta": "eta",
            "CorrT1JetArea": "area",
            "CorrT1JetMuonSubtrFactor": "muonSubtrFactor",
            "CorrT1JetMuonSubtrDeltaPhi": "muonSubtrDeltaPhi",
            "CorrT1JetEmEF": "EmEF",
        }
    )

    raw_met = events.RawPFMET
    corrt1jets = events.CorrT1METJet
    corrt1jets["Rho"] = ak.broadcast_arrays(
        events.Rho.fixedGridRhoFastjetAll, corrt1jets.rawPt
    )[0]

    return {
        "events": events,
        "evaluator": ev,
        "name_map": name_map,
        "corrected_jets": corrected_jets,
        "pfmet": pfmet,
        "raw_met": raw_met,
        "corrt1jets": corrt1jets,
        "jec_cache": jec_cache,
    }


def _independent_type1_delta(
    raw_pt,
    muon_subtr_factor,
    muon_subtr_dphi,
    phi,
    eta,
    area,
    rho,
    em_pass,
    jec_L1,
    jec_L1L2L3,
):
    """Independent Type-1 (delta_px, delta_py), using raw pT and jagged inputs."""

    def inputs(corr):
        avail = {"JetPt": raw_pt, "JetEta": eta, "JetA": area, "Rho": rho}
        return {k: avail[k] for k in corr.signature}

    f_L1 = jec_L1.getCorrection(**inputs(jec_L1))
    f_L1L2L3 = jec_L1L2L3.getCorrection(**inputs(jec_L1L2L3))
    pt_noMuRaw = raw_pt * (1 - muon_subtr_factor)
    phi_noMuRaw = muon_subtr_dphi + phi
    pt_L1 = pt_noMuRaw * f_L1
    pt_L1L2L3 = pt_noMuRaw * f_L1L2L3
    mask = (pt_L1L2L3 > 15.0) & (abs(eta) < 5.2) & em_pass
    diff = ak.where(mask, pt_L1L2L3 - pt_L1, 0.0)
    return (
        ak.sum(diff * np.cos(phi_noMuRaw), axis=1),
        ak.sum(diff * np.sin(phi_noMuRaw), axis=1),
    )


def test_corrected_met_type1_closure():
    """Type-1 MET closure: (1) matches an independent recomputation from the
    preserved raw pT (fails for ``corrected_pt * (1-rawFactor)``); (2) lands
    closer to the stored production PFMET than the raw MET does."""
    from coffea.jetmet_tools import CorrectedMETFactory, FactorizedJetCorrector

    s = _build_type1_summer22_inputs()
    ev, name_map = s["evaluator"], s["name_map"]
    corrected_jets, pfmet, raw_met, corrt1jets, jec_cache = (
        s["corrected_jets"],
        s["pfmet"],
        s["raw_met"],
        s["corrt1jets"],
        s["jec_cache"],
    )

    jec_L1 = FactorizedJetCorrector(**{_SUMMER22_LEVELS[0]: ev[_SUMMER22_LEVELS[0]]})
    jec_L1L2L3 = FactorizedJetCorrector(**{name: ev[name] for name in _SUMMER22_LEVELS})

    met_factory = CorrectedMETFactory(name_map, jec_L1L2L3=jec_L1L2L3, jec_L1=jec_L1)
    corrected_met = met_factory.build(
        pfmet,
        corrected_jets,
        lazy_cache=jec_cache,
        RawMET=raw_met,
        CorrT1METJets=corrt1jets,
    )

    # --- 1. Independent-formula closure using pt_raw ---
    cj = corrected_jets
    rho_jet = ak.broadcast_arrays(cj["Rho"], cj.pt)[0]
    jet_dpx, jet_dpy = _independent_type1_delta(
        cj["pt_raw"],
        cj["muonSubtrFactor"],
        cj["muonSubtrDeltaPhi"],
        cj["phi"],
        cj["eta"],
        cj["area"],
        rho_jet,
        (cj["chEmEF"] + cj["neEmEF"]) < 0.9,
        jec_L1,
        jec_L1L2L3,
    )
    rho_corrt1 = ak.broadcast_arrays(corrt1jets["Rho"], corrt1jets.rawPt)[0]
    c1_dpx, c1_dpy = _independent_type1_delta(
        corrt1jets["rawPt"],
        corrt1jets["muonSubtrFactor"],
        corrt1jets["muonSubtrDeltaPhi"],
        corrt1jets["phi"],
        corrt1jets["eta"],
        corrt1jets["area"],
        rho_corrt1,
        corrt1jets["EmEF"] < 0.9,
        jec_L1,
        jec_L1L2L3,
    )
    exp_x = raw_met.pt * np.cos(raw_met.phi) - (jet_dpx + c1_dpx)
    exp_y = raw_met.pt * np.sin(raw_met.phi) - (jet_dpy + c1_dpy)
    exp_pt = np.hypot(exp_x, exp_y)

    assert ak.all(np.isclose(exp_pt, corrected_met.pt, rtol=1e-5, atol=1e-3)), (
        "Type-1 MET does not match independent recomputation from raw pT — "
        "check the raw-pT reconstruction."
    )

    # --- 2. Physics closure against the stored (production) Type-1 MET ---
    stored = pfmet.pt  # NanoAOD-stored, already Type-1 corrected
    dist_type1 = ak.mean(abs(corrected_met.pt - stored))
    dist_raw = ak.mean(abs(raw_met.pt - stored))
    assert dist_type1 < dist_raw, (
        f"Type-1 correction did not move MET toward the stored PFMET "
        f"(|type1-stored|={dist_type1:.3f} vs |raw-stored|={dist_raw:.3f})"
    )


class _ConstantCorrector:
    """Minimal corrector with the interface used by CorrectedMETFactory."""

    signature = ["JetPt"]

    def __init__(self, value):
        self.value = value

    def getCorrection(self, **kwargs):
        return ak.ones_like(kwargs["JetPt"]) * self.value


def _type1_test_name_map():
    return {
        "METpt": "pt",
        "METphi": "phi",
        "JetPt": "pt",
        "JetPhi": "phi",
        "JetEta": "eta",
        "JetA": "area",
        "ptRaw": "pt_raw",
        "UnClusteredEnergyDeltaX": "MetUnclustEnUpDeltaX",
        "UnClusteredEnergyDeltaY": "MetUnclustEnUpDeltaY",
        "RawMETpt": "pt",
        "RawMETphi": "phi",
        "JetMuonSubtrFactor": "muonSubtrFactor",
        "JetMuonSubtrDeltaPhi": "muonSubtrDeltaPhi",
        "JetChEmEF": "chEmEF",
        "JetNeEmEF": "neEmEF",
        "CorrT1JetPt": "rawPt",
        "CorrT1JetPhi": "phi",
        "CorrT1JetEta": "eta",
        "CorrT1JetArea": "area",
        "CorrT1JetMuonSubtrFactor": "muonSubtrFactor",
        "CorrT1JetMuonSubtrDeltaPhi": "muonSubtrDeltaPhi",
        "CorrT1JetEmEF": "EmEF",
        "CorrT1JetJERSmearFactor": "jerSmearFactor",
    }


def _type1_test_met(size, dx=0.0, dy=0.0):
    met = ak.Array(
        {
            "pt": np.full(size, 100.0),
            "phi": np.zeros(size),
            "MetUnclustEnUpDeltaX": np.full(size, dx),
            "MetUnclustEnUpDeltaY": np.full(size, dy),
        }
    )
    raw_met = ak.Array({"pt": np.full(size, 100.0), "phi": np.zeros(size)})
    return met, raw_met


def _type1_test_jet(raw_pt, *, eta=0.0, phi=0.0, muon=0.0, dphi=0.0, em=0.0):
    return {
        "pt_raw": raw_pt,
        "pt": 2.0 * raw_pt,
        "eta": eta,
        "phi": phi,
        "area": 1.0,
        "muonSubtrFactor": muon,
        "muonSubtrDeltaPhi": dphi,
        "chEmEF": em,
        "neEmEF": 0.0,
    }


def _type1_test_corrt1_jet(raw_pt, *, eta=0.0, phi=0.0, muon=0.0, dphi=0.0, em=0.0):
    return {
        "rawPt": raw_pt,
        "eta": eta,
        "phi": phi,
        "area": 1.0,
        "muonSubtrFactor": muon,
        "muonSubtrDeltaPhi": dphi,
        "EmEF": em,
    }


def test_corrected_met_type1_hardcoded():
    """Check Type-1 recipe arithmetic."""
    from coffea.jetmet_tools import CorrectedMETFactory

    name_map = _type1_test_name_map()
    factory = CorrectedMETFactory(
        name_map,
        jec_L1=_ConstantCorrector(1.0),
        jec_L1L2L3=_ConstantCorrector(2.0),
    )

    # Each event isolates one component:
    jets = ak.Array(
        [
            [_type1_test_jet(20.0)],  # Jet-only
            [],  # CorrT1-only
            [_type1_test_jet(20.0)],  # Combined
            [_type1_test_jet(7.5)],  # corrected pT = 15: rejected
            [_type1_test_jet(20.0, eta=5.2)],  # eta boundary: rejected
            [_type1_test_jet(20.0, em=0.9)],  # EM boundary: rejected
            [_type1_test_jet(8.0)],  # corrected pT = 16: accepted
            [_type1_test_jet(20.0, muon=0.25, dphi=np.pi / 2.0)],  # Muon subtraction
            [],
            [],
            [],
            [],
        ]
    )
    corrt1jets = ak.Array(
        [
            [],
            [_type1_test_corrt1_jet(10.0)],
            [_type1_test_corrt1_jet(10.0)],
            [],
            [],
            [],
            [],
            [],
            [_type1_test_corrt1_jet(7.5)],  # corrected pT = 15: rejected
            [_type1_test_corrt1_jet(10.0, eta=5.2)],  # eta boundary: rejected
            [_type1_test_corrt1_jet(10.0, em=0.9)],  # EM boundary: rejected
            [_type1_test_corrt1_jet(8.0)],  # corrected pT = 16: accepted
        ]
    )
    met, raw_met = _type1_test_met(len(jets))
    corrected = factory.build(
        met, jets, lazy_cache=None, RawMET=raw_met, CorrT1METJets=corrt1jets
    )

    assert np.allclose(
        ak.to_numpy(corrected.pt[:7]), [80.0, 90.0, 70.0, 100.0, 100.0, 100.0, 92.0]
    )
    assert np.allclose(ak.to_numpy(corrected.phi[:7]), 0.0, atol=1e-12)
    assert np.isclose(corrected.pt[7], np.hypot(100.0, 15.0))
    assert np.isclose(corrected.phi[7], np.arctan2(-15.0, 100.0))
    assert np.allclose(ak.to_numpy(corrected.pt[8:12]), [100.0, 100.0, 100.0, 92.0])
    assert np.allclose(ak.to_numpy(corrected.phi[8:12]), 0.0, atol=1e-12)

    # The smeared event checks nominal JER, JER up/down on both collections,
    # JES on both collections, the nominal-JER reference, and a
    # two-dimensional unclustered-energy displacement.
    jet = _type1_test_jet(20.0)
    jet.update(
        {
            "pt": 44.0,
            "pt_jec": 40.0,
            "jet_energy_resolution_correction": 1.1,
            "JER": {"up": {"pt": 48.0}, "down": {"pt": 36.0}},
            "JES_Total": {"up": {"pt": 44.0}, "down": {"pt": 44.0}},
        }
    )
    corrt1jet = _type1_test_corrt1_jet(10.0)
    corrt1jet.update(
        {
            "jerSmearFactor": 1.1,
            "JER": {
                "up": {"jerSmearFactor": 1.2},
                "down": {"jerSmearFactor": 0.9},
            },
        }
    )
    met, raw_met = _type1_test_met(1, dx=2.0, dy=3.0)
    smeared = CorrectedMETFactory(
        name_map,
        jec_L1=_ConstantCorrector(1.0),
        jec_L1L2L3=_ConstantCorrector(2.0),
        jes_uncertainties={"JES_Total": _ConstantCorrector(0.1)},
        is_t1_smeared_met=True,
    ).build(
        met,
        ak.Array([[jet]]),
        lazy_cache=None,
        RawMET=raw_met,
        CorrT1METJets=ak.Array([[corrt1jet]]),
    )

    assert np.isclose(smeared.pt[0], 64.0)
    assert np.isclose(smeared.phi[0], 0.0)
    assert np.isclose(smeared.JER.up.pt[0], 58.0)
    assert np.isclose(smeared.JER.down.pt[0], 76.0)
    assert np.isclose(smeared.JES_Total.up.pt[0], 58.0)
    assert np.isclose(smeared.JES_Total.down.pt[0], 70.0)
    assert np.isclose(smeared.MET_UnclusteredEnergy.up.pt[0], np.hypot(66.0, 3.0))
    assert np.isclose(smeared.MET_UnclusteredEnergy.up.phi[0], np.arctan2(3.0, 66.0))
    assert np.isclose(smeared.MET_UnclusteredEnergy.down.pt[0], np.hypot(62.0, 3.0))
    assert np.isclose(smeared.MET_UnclusteredEnergy.down.phi[0], np.arctan2(-3.0, 62.0))


def test_corrected_met_type1_correctionlib_total_jes():
    """Tests correctionlib Total-JES Type-1 corrections"""
    correctionlib = pytest.importorskip("correctionlib")
    from coffea.jetmet_tools import CorrectedMETFactory, CorrectionLibJEC

    s = _build_type1_summer22_inputs()
    name_map = s["name_map"]
    corrected_jets = s["corrected_jets"]
    nominal_variants = ak.zip(
        {"up": corrected_jets, "down": corrected_jets},
        depth_limit=1,
        with_name="JetSystematic",
    )
    corrected_jets = ak.with_field(corrected_jets, nominal_variants, "JES_Total")

    cset = correctionlib.CorrectionSet.from_file(
        "tests/samples/jet_jerc_Summer22_V3.json.gz"
    )
    jec_L1 = CorrectionLibJEC(cset[f"{_SUMMER22_TAG}_L1FastJet_{_SUMMER22_JT}"])
    jec_L1L2L3 = CorrectionLibJEC(
        cset.compound[f"{_SUMMER22_TAG}_L1L2L3Res_{_SUMMER22_JT}"]
    )
    total_jes = CorrectionLibJEC(cset[f"{_SUMMER22_TAG}_Total_{_SUMMER22_JT}"])
    corrected_met = CorrectedMETFactory(
        name_map,
        jec_L1L2L3=jec_L1L2L3,
        jec_L1=jec_L1,
        jes_uncertainties={"JES_Total": total_jes},
    ).build(
        s["pfmet"],
        corrected_jets,
        lazy_cache=s["jec_cache"],
        RawMET=s["raw_met"],
        CorrT1METJets=s["corrt1jets"],
    )

    assert "JES_Total" in ak.fields(corrected_met)
    assert ak.fields(corrected_met.JES_Total) == ["up", "down"]
    for direction in ("up", "down"):
        variation = corrected_met.JES_Total[direction]
        assert "pt" in ak.fields(variation)
        assert "phi" in ak.fields(variation)
        assert ak.all(np.isfinite(variation.pt))
        assert ak.all(np.isfinite(variation.phi))
    assert not ak.all(corrected_met.JES_Total.up.pt == corrected_met.pt)
    assert not ak.all(corrected_met.JES_Total.down.pt == corrected_met.pt)
    assert not ak.all(corrected_met.JES_Total.up.pt == corrected_met.JES_Total.down.pt)
