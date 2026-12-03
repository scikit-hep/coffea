import awkward
import numpy
from copy import copy


def corrected_polar_met(met_pt, met_phi, jet_pt, jet_phi, jet_pt_orig, deltas=None):
    sj, cj = numpy.sin(jet_phi), numpy.cos(jet_phi)
    x = met_pt * numpy.cos(met_phi) - awkward.sum(
        jet_pt * cj - jet_pt_orig * cj, axis=1
    )
    y = met_pt * numpy.sin(met_phi) - awkward.sum(
        jet_pt * sj - jet_pt_orig * sj, axis=1
    )
    if deltas:
        positive, dx, dy = deltas
        x = x + dx if positive else x - dx
        y = y + dy if positive else y - dy
    return awkward.zip({"pt": numpy.hypot(x, y), "phi": numpy.arctan2(y, x)})


def corrected_type1_met(
    raw_met_pt, raw_met_phi, delta_px, delta_py, positive=None, dx=None, dy=None
):
    """Compute Type-1 corrected MET from pre-computed jet delta sums.

    Parameters
    ----------
    raw_met_pt, raw_met_phi : array
        Raw (uncorrected) MET pt and phi.
    delta_px, delta_py : array
        Per-event sum of (pt_noMuL1L2L3 - pt_noMuL1) * cos/sin(phi_noMuRaw)
        from both Jet and CorrT1METJet collections.
    positive : bool or None
        If not None, shift by unclustered energy (True=up, False=down).
    dx, dy : array or None
        Unclustered energy delta x/y.
    """
    x = raw_met_pt * numpy.cos(raw_met_phi) - delta_px
    y = raw_met_pt * numpy.sin(raw_met_phi) - delta_py
    if positive is not None and dx is not None and dy is not None:
        x = x + dx if positive else x - dx
        y = y + dy if positive else y - dy

    return awkward.zip(
        {"pt": numpy.hypot(x, y), "phi": numpy.arctan2(y, x)}, depth_limit=1
    )


# Required name_map keys for Type-1 mode (Jet collection)
_TYPE1_JET_KEYS = [
    "RawMETpt",
    "RawMETphi",
    "JetMuonSubtrFactor",
    "JetMuonSubtrDeltaPhi",
    "JetChEmEF",
    "JetNeEmEF",
]

# Required name_map keys when CorrT1METJet is used
_TYPE1_CORRT1_KEYS = [
    "CorrT1JetPt",
    "CorrT1JetPhi",
    "CorrT1JetEta",
    "CorrT1JetArea",
    "CorrT1JetMuonSubtrFactor",
    "CorrT1JetMuonSubtrDeltaPhi",
    "CorrT1JetEmEF",
]


def _ensure_jet_raw_pt_field(jets, name_map):
    """Ensure that the jet array carries a raw jet pT field.

    If ``name_map["ptRaw"]`` is missing from ``jets.fields``, try to derive it
    from ``name_map["JetRawFactor"]`` (and ``JetPt_orig`` if present, else ``JetPt``).
    """
    raw_field = name_map["ptRaw"]
    if raw_field in jets.fields:
        return jets

    raw_factor_key = name_map.get("JetRawFactor")
    if raw_factor_key is None or raw_factor_key not in jets.fields:
        raise ValueError(
            f"Type-1 MET needs a raw jet pT: add a {raw_field!r} field "
            "(e.g. 'pt_raw = (1 - rawFactor) * pt' before jet correction) or "
            "provide a 'JetRawFactor' name mapping so it can be derived."
        )

    orig_key = name_map["JetPt"] + "_orig"
    base_pt = jets[orig_key] if orig_key in jets.fields else jets[name_map["JetPt"]]
    return awkward.with_field(jets, base_pt * (1.0 - jets[raw_factor_key]), raw_field)


def _compute_jec_factors(jets, name_map, jec_L1, jec_L1L2L3):
    """Compute L1 and L1L2L3 JEC factors for the Jet collection.

    Flattens jagged arrays to numpy before calling JEC correctors
    (forces eager evaluation, avoiding awkward.virtual), then unflattens back.

    Returns
    -------
    factor_L1, factor_L1L2L3 : awkward.Array
        Jagged arrays of JEC factors matching jets shape.
    """
    jet_pt_raw = jets[name_map["ptRaw"]]

    counts = awkward.num(jets)

    # Build and flatten JEC inputs for L1 — use numpy.asarray for eager eval
    jec_inputs_L1 = {}
    for k in jec_L1.signature:
        if k == "JetPt":
            jec_inputs_L1[k] = numpy.asarray(awkward.flatten(jet_pt_raw))
        else:
            jec_inputs_L1[k] = numpy.asarray(awkward.flatten(jets[name_map[k]]))
    flat_factor_L1 = awkward.values_astype(
        jec_L1.getCorrection(**jec_inputs_L1), numpy.float32
    )
    factor_L1 = awkward.unflatten(flat_factor_L1, counts)

    # Build and flatten JEC inputs for L1L2L3
    jec_inputs_L1L2L3 = {}
    for k in jec_L1L2L3.signature:
        if k == "JetPt":
            jec_inputs_L1L2L3[k] = numpy.asarray(awkward.flatten(jet_pt_raw))
        else:
            jec_inputs_L1L2L3[k] = numpy.asarray(awkward.flatten(jets[name_map[k]]))
    flat_factor_L1L2L3 = awkward.values_astype(
        jec_L1L2L3.getCorrection(**jec_inputs_L1L2L3), numpy.float32
    )
    factor_L1L2L3 = awkward.unflatten(flat_factor_L1L2L3, counts)

    return factor_L1, factor_L1L2L3


def _compute_corrt1_jec_factors(corrt1jets, name_map, jec_L1, jec_L1L2L3):
    """Compute L1 and L1L2L3 JEC factors for the CorrT1METJet collection.

    Flattens jagged arrays to numpy before calling JEC correctors
    (forces eager evaluation), then unflattens back.

    Returns
    -------
    factor_L1, factor_L1L2L3 : awkward.Array
        Jagged arrays of JEC factors matching corrt1jets shape.
    """
    raw_pt = corrt1jets[name_map["CorrT1JetPt"]]
    counts = awkward.num(corrt1jets)

    # Build and flatten JEC inputs for L1
    jec_inputs_L1 = {}
    for k in jec_L1.signature:
        if k == "JetPt":
            jec_inputs_L1[k] = numpy.asarray(awkward.flatten(raw_pt))
        elif k == "JetEta":
            jec_inputs_L1[k] = numpy.asarray(
                awkward.flatten(corrt1jets[name_map["CorrT1JetEta"]])
            )
        elif k == "JetA":
            jec_inputs_L1[k] = numpy.asarray(
                awkward.flatten(corrt1jets[name_map["CorrT1JetArea"]])
            )
        elif k == "Rho":
            jec_inputs_L1[k] = numpy.asarray(
                awkward.flatten(corrt1jets[name_map["Rho"]])
            )
        else:
            jec_inputs_L1[k] = numpy.asarray(awkward.flatten(corrt1jets[name_map[k]]))
    flat_factor_L1 = awkward.values_astype(
        jec_L1.getCorrection(**jec_inputs_L1), numpy.float32
    )
    factor_L1 = awkward.unflatten(flat_factor_L1, counts)

    # Build and flatten JEC inputs for L1L2L3
    jec_inputs_L1L2L3 = {}
    for k in jec_L1L2L3.signature:
        if k == "JetPt":
            jec_inputs_L1L2L3[k] = numpy.asarray(awkward.flatten(raw_pt))
        elif k == "JetEta":
            jec_inputs_L1L2L3[k] = numpy.asarray(
                awkward.flatten(corrt1jets[name_map["CorrT1JetEta"]])
            )
        elif k == "JetA":
            jec_inputs_L1L2L3[k] = numpy.asarray(
                awkward.flatten(corrt1jets[name_map["CorrT1JetArea"]])
            )
        elif k == "Rho":
            jec_inputs_L1L2L3[k] = numpy.asarray(
                awkward.flatten(corrt1jets[name_map["Rho"]])
            )
        else:
            jec_inputs_L1L2L3[k] = numpy.asarray(
                awkward.flatten(corrt1jets[name_map[k]])
            )
    flat_factor_L1L2L3 = awkward.values_astype(
        jec_L1L2L3.getCorrection(**jec_inputs_L1L2L3), numpy.float32
    )
    factor_L1L2L3 = awkward.unflatten(flat_factor_L1L2L3, counts)

    return factor_L1, factor_L1L2L3


def _compute_jet_type1_deltas_with_factors(
    jets, name_map, factor_L1, factor_L1L2L3, pt_scale_factor=None
):
    """Compute per-jet Type-1 MET correction deltas using pre-computed JEC factors.

    Returns an awkward record with fields ``delta_px`` and ``delta_py``
    (per-event sums from selected jets).

    Parameters
    ----------
    jets : awkward.Array
        The corrected jets array (jagged).
    name_map : dict
        Name map with Jet field mappings.
    factor_L1, factor_L1L2L3 : awkward.Array
        Pre-computed JEC factors (jagged, matching jets shape).
    pt_scale_factor : awkward.Array or None
        If provided, scale the full L1L2L3-corrected jet pT (for JES/JER
        variations). The nominal no-muon pT is still used for jet selection.
    """
    # Step 1: muon-subtracted raw pT and phi
    muon_substr_factor = jets[name_map["JetMuonSubtrFactor"]]
    muon_substr_dphi = jets[name_map["JetMuonSubtrDeltaPhi"]]
    jet_phi = jets[name_map["JetPhi"]]

    jet_pt_raw = jets[name_map["ptRaw"]]
    # Match types to CMSJMECalculators
    pt_noMuRaw = awkward.values_astype(
        jet_pt_raw * (1.0 - muon_substr_factor), numpy.float64
    )
    muon_pt = awkward.values_astype(jet_pt_raw * muon_substr_factor, numpy.float64)
    phi_noMuRaw = muon_substr_dphi + jet_phi

    # Step 2: apply pre-computed JEC factors
    pt_noMuL1 = pt_noMuRaw * factor_L1
    pt_noMuL1L2L3 = pt_noMuRaw * factor_L1L2L3

    # Step 3: selection cuts
    chEmEF = jets[name_map["JetChEmEF"]]
    neEmEF = jets[name_map["JetNeEmEF"]]
    mask = (
        (pt_noMuL1L2L3 > 15.0)
        & (numpy.abs(jets[name_map["JetEta"]]) < 5.2)  # JERC tutorial adds this
        & ((chEmEF + neEmEF) < 0.9)
    )

    # Step 4: vectorial sum of (pt_noMuL1L2L3 - pt_noMuL1) for selected jets
    if pt_scale_factor is None:
        diff_pt = pt_noMuL1L2L3 - pt_noMuL1
    else:
        pt_L1 = pt_noMuL1 + muon_pt
        pt_L1L2L3 = pt_noMuL1L2L3 + muon_pt
        diff_pt = pt_L1L2L3 * pt_scale_factor - pt_L1

    diff_pt = awkward.where(mask, diff_pt, 0.0)
    delta_px = awkward.sum(diff_pt * numpy.cos(phi_noMuRaw), axis=1)
    delta_py = awkward.sum(diff_pt * numpy.sin(phi_noMuRaw), axis=1)

    return awkward.zip({"delta_px": delta_px, "delta_py": delta_py}, depth_limit=1)


def _compute_corrt1_type1_deltas_with_factors(
    corrt1jets, name_map, factor_L1, factor_L1L2L3, pt_scale_factor=None
):
    """Compute per-jet Type-1 MET correction deltas for CorrT1METJet using pre-computed JEC factors.

    Returns an awkward record with fields ``delta_px`` and ``delta_py``.
    """
    # Step 1: muon-subtracted raw pT and phi
    raw_pt = corrt1jets[name_map["CorrT1JetPt"]]
    muon_substr_factor = corrt1jets[name_map["CorrT1JetMuonSubtrFactor"]]
    muon_substr_dphi = corrt1jets[name_map["CorrT1JetMuonSubtrDeltaPhi"]]
    jet_phi = corrt1jets[name_map["CorrT1JetPhi"]]

    # Match types to CMSJMECalculators
    pt_noMuRaw = awkward.values_astype(
        raw_pt * (1.0 - muon_substr_factor), numpy.float64
    )
    phi_noMuRaw = muon_substr_dphi + jet_phi
    muon_pt = awkward.values_astype(raw_pt * muon_substr_factor, numpy.float64)

    # Step 2: apply pre-computed JEC factors
    pt_noMuL1 = pt_noMuRaw * factor_L1
    pt_noMuL1L2L3 = pt_noMuRaw * factor_L1L2L3

    # Step 3: selection cuts
    emEF = corrt1jets[name_map["CorrT1JetEmEF"]]
    mask = (
        (pt_noMuL1L2L3 > 15.0)
        & (numpy.abs(corrt1jets[name_map["CorrT1JetEta"]]) < 5.2)
        & (emEF < 0.9)
    )

    # Step 4: vectorial sum
    if pt_scale_factor is None:
        diff_pt = pt_noMuL1L2L3 - pt_noMuL1
    else:
        pt_L1 = pt_noMuL1 + muon_pt
        pt_L1L2L3 = pt_noMuL1L2L3 + muon_pt
        diff_pt = pt_L1L2L3 * pt_scale_factor - pt_L1

    diff_pt = awkward.where(mask, diff_pt, 0.0)
    delta_px = awkward.sum(diff_pt * numpy.cos(phi_noMuRaw), axis=1)
    delta_py = awkward.sum(diff_pt * numpy.sin(phi_noMuRaw), axis=1)

    return awkward.zip({"delta_px": delta_px, "delta_py": delta_py}, depth_limit=1)


def _evaluate_jet_jes_uncertainty(
    jets, name_map, jes_uncertainty, pt_L1L2L3, is_corrt1=False
):
    """Evaluate a JES uncertainty source on CorrT1METJet.

    CMSJMECalculators evaluates JES uncertainty sources at the full corrected jet pT
    (no-muon corrected pT plus the uncorrected muon component).
    """

    if is_corrt1:
        key_remap = {
            "JetEta": "CorrT1JetEta",
            "JetA": "CorrT1JetArea",
        }
    else:
        key_remap = {"JetEta": "JetEta", "JetA": "JetA"}

    counts = awkward.num(jets)
    inputs = {}
    for key in jes_uncertainty.signature:
        if key == "JetPt":
            inputs[key] = numpy.asarray(awkward.flatten(pt_L1L2L3))
        else:
            inputs[key] = numpy.asarray(
                awkward.flatten(jets[name_map[key_remap.get(key, key)]])
            )

    return awkward.unflatten(
        awkward.values_astype(jes_uncertainty.getCorrection(**inputs), numpy.float32),
        counts,
    )


def _compute_type1_jes_deltas_with_factors(
    jets,
    name_map,
    factor_L1,
    factor_L1L2L3,
    jes_uncertainty,
    nominal_smear_factor=None,
    *,
    is_corrt1=False,
):
    """Compute Jet or CorrT1METJet Type-1 JES up/down deltas.

    The Type-1 jet selection is made using nominal no-muon L1L2L3 pT.
    The JES source is then evaluated at the full Type-1 corrected jet pT and
    applied as ``1 +/- delta``, matching CMSJMECalculators.
    """
    if is_corrt1:
        jet_pt_raw = jets[name_map["CorrT1JetPt"]]
        muon_subtr_factor = jets[name_map["CorrT1JetMuonSubtrFactor"]]
        muon_subtr_dphi = jets[name_map["CorrT1JetMuonSubtrDeltaPhi"]]
        jet_phi = jets[name_map["CorrT1JetPhi"]]
        jet_eta = jets[name_map["CorrT1JetEta"]]
        emEF = jets[name_map["CorrT1JetEmEF"]]
    else:
        jet_pt_raw = jets[name_map["ptRaw"]]
        muon_subtr_factor = jets[name_map["JetMuonSubtrFactor"]]
        muon_subtr_dphi = jets[name_map["JetMuonSubtrDeltaPhi"]]
        jet_phi = jets[name_map["JetPhi"]]
        jet_eta = jets[name_map["JetEta"]]
        emEF = jets[name_map["JetChEmEF"]] + jets[name_map["JetNeEmEF"]]

    # Match types to CMSJMECalculators
    pt_noMuRaw = awkward.values_astype(
        jet_pt_raw * (1.0 - muon_subtr_factor), numpy.float64
    )
    muon_pt = awkward.values_astype(jet_pt_raw * muon_subtr_factor, numpy.float64)
    phi_noMuRaw = muon_subtr_dphi + jet_phi

    pt_noMuL1 = pt_noMuRaw * factor_L1
    pt_noMuL1L2L3 = pt_noMuRaw * factor_L1L2L3
    pt_L1 = pt_noMuL1 + muon_pt
    pt_L1L2L3 = pt_noMuL1L2L3 + muon_pt

    mask = (pt_noMuL1L2L3 > 15.0) & (numpy.abs(jet_eta) < 5.2) & (emEF < 0.9)

    delta = _evaluate_jet_jes_uncertainty(
        jets,
        name_map,
        jes_uncertainty,
        pt_L1L2L3,
        is_corrt1=is_corrt1,
    )

    if nominal_smear_factor is None:
        nominal_smear_factor = 1.0
    # CMSJMECalculators offsets the L1 reference by the nominal JER contribution before
    # constructing JES branches. JES and JER are additive around the smeared
    # nominal rather than multiplying the JES delta by the JER factor.
    pt_L1_reference = pt_L1 + pt_L1L2L3 * (1.0 - nominal_smear_factor)
    diff_pt_up = awkward.where(mask, pt_L1L2L3 * (1.0 + delta) - pt_L1_reference, 0.0)
    diff_pt_down = awkward.where(mask, pt_L1L2L3 * (1.0 - delta) - pt_L1_reference, 0.0)

    cos_phi = numpy.cos(phi_noMuRaw)
    sin_phi = numpy.sin(phi_noMuRaw)

    return awkward.zip(
        {
            "up_delta_px": awkward.sum(diff_pt_up * cos_phi, axis=1),
            "up_delta_py": awkward.sum(diff_pt_up * sin_phi, axis=1),
            "down_delta_px": awkward.sum(diff_pt_down * cos_phi, axis=1),
            "down_delta_py": awkward.sum(diff_pt_down * sin_phi, axis=1),
        },
        depth_limit=1,
    )


class CorrectedMETFactory(object):
    def __init__(
        self,
        name_map,
        jec_L1L2L3=None,
        jec_L1=None,
        jes_uncertainties=None,
        is_t1_smeared_met=False,
    ):
        # Validate that both or neither JEC corrector is provided
        if (jec_L1L2L3 is None) != (jec_L1 is None):
            raise ValueError(
                "Both jec_L1L2L3 and jec_L1 must be provided together, or neither."
            )

        self.type1_mode = jec_L1L2L3 is not None
        self.jec_L1L2L3 = jec_L1L2L3
        self.jec_L1 = jec_L1
        self.jes_uncertainties = dict(jes_uncertainties or {})
        self.is_t1_smeared_met = is_t1_smeared_met

        # Always require legacy keys
        for name in [
            "METpt",
            "METphi",
            "JetPt",
            "JetPhi",
            "ptRaw",
            "UnClusteredEnergyDeltaX",
            "UnClusteredEnergyDeltaY",
        ]:
            if name not in name_map or name_map[name] is None:
                raise ValueError(
                    f"There is no name mapping for {name}, which is needed for CorrectedMETFactory"
                )

        # In Type-1 mode, validate additional required keys
        if self.type1_mode:
            for name in _TYPE1_JET_KEYS:
                if name not in name_map or name_map[name] is None:
                    raise ValueError(
                        f"There is no name mapping for {name}, which is needed for "
                        f"CorrectedMETFactory in Type-1 mode"
                    )

        self.name_map = name_map

    def build(self, MET, corrected_jets, lazy_cache, RawMET=None, CorrT1METJets=None):
        if not isinstance(MET, awkward.highlevel.Array) or not isinstance(
            corrected_jets, awkward.highlevel.Array
        ):
            raise Exception(
                "'MET' and 'corrected_jets' must be an awkward array of some kind!"
            )

        if self.type1_mode:
            if RawMET is None:
                raise ValueError(
                    "RawMET is required when CorrectedMETFactory is in Type-1 mode "
                    "(jec_L1L2L3 and jec_L1 were provided)."
                )
            if CorrT1METJets is not None:
                # Validate CorrT1 name_map keys
                for name in _TYPE1_CORRT1_KEYS:
                    if name not in self.name_map or self.name_map[name] is None:
                        raise ValueError(
                            f"There is no name mapping for {name}, which is needed "
                            f"when CorrT1METJets is provided"
                        )
            return self._build_type1(MET, corrected_jets, RawMET, CorrT1METJets)

        # --- Legacy path ---
        return self._build_legacy(MET, corrected_jets, lazy_cache)

    def _build_legacy(self, MET, corrected_jets, lazy_cache):
        """Legacy MET correction path — identical to the original implementation."""
        if lazy_cache is None:
            raise Exception(
                "CorrectedMETFactory requires a awkward-array cache to function correctly."
            )
        lazy_cache = awkward._util.MappingProxy.maybe_wrap(lazy_cache)

        length = len(MET)
        form = awkward.forms.RecordForm(
            {
                "pt": MET[self.name_map["METpt"]].layout.form,
                "phi": MET[self.name_map["METphi"]].layout.form,
            },
        )

        def make_variant(*args):
            variant = copy(MET)
            corrected_met = awkward.virtual(
                corrected_polar_met,
                args=args,
                length=length,
                form=form,
                cache=lazy_cache,
            )
            variant[self.name_map["METpt"]] = awkward.virtual(
                lambda: awkward.materialized(corrected_met.pt),
                length=length,
                form=form.contents["pt"],
                cache=lazy_cache,
            )
            variant[self.name_map["METphi"]] = awkward.virtual(
                lambda: awkward.materialized(corrected_met.phi),
                length=length,
                form=form.contents["phi"],
                cache=lazy_cache,
            )
            return variant

        def lazy_variant(unc, metpt, metphi, jetpt, jetphi, jetpt_orig):
            return awkward.zip(
                {
                    "up": make_variant(
                        MET[metpt],
                        MET[metphi],
                        corrected_jets[unc].up[jetpt],
                        corrected_jets[unc].up[jetphi],
                        corrected_jets[unc].up[jetpt_orig],
                    ),
                    "down": make_variant(
                        MET[metpt],
                        MET[metphi],
                        corrected_jets[unc].down[jetpt],
                        corrected_jets[unc].down[jetphi],
                        corrected_jets[unc].down[jetpt_orig],
                    ),
                },
                depth_limit=1,
                with_name="METSystematic",
            )

        out = make_variant(
            MET[self.name_map["METpt"]],
            MET[self.name_map["METphi"]],
            corrected_jets[self.name_map["JetPt"]],
            corrected_jets[self.name_map["JetPhi"]],
            corrected_jets[self.name_map["JetPt"] + "_orig"],
        )
        out[self.name_map["METpt"] + "_orig"] = MET[self.name_map["METpt"]]
        out[self.name_map["METphi"] + "_orig"] = MET[self.name_map["METphi"]]

        out_dict = {field: out[field] for field in awkward.fields(out)}

        out_dict["MET_UnclusteredEnergy"] = awkward.zip(
            {
                "up": make_variant(
                    MET[self.name_map["METpt"]],
                    MET[self.name_map["METphi"]],
                    corrected_jets[self.name_map["JetPt"]],
                    corrected_jets[self.name_map["JetPhi"]],
                    corrected_jets[self.name_map["JetPt"] + "_orig"],
                    (
                        True,
                        MET[self.name_map["UnClusteredEnergyDeltaX"]],
                        MET[self.name_map["UnClusteredEnergyDeltaY"]],
                    ),
                ),
                "down": make_variant(
                    MET[self.name_map["METpt"]],
                    MET[self.name_map["METphi"]],
                    corrected_jets[self.name_map["JetPt"]],
                    corrected_jets[self.name_map["JetPhi"]],
                    corrected_jets[self.name_map["JetPt"] + "_orig"],
                    (
                        False,
                        MET[self.name_map["UnClusteredEnergyDeltaX"]],
                        MET[self.name_map["UnClusteredEnergyDeltaY"]],
                    ),
                ),
            },
            depth_limit=1,
            with_name="METSystematic",
        )

        for unc in filter(
            lambda x: x.startswith(("JER", "JES")), awkward.fields(corrected_jets)
        ):
            out_dict[unc] = awkward.virtual(
                lazy_variant,
                args=(
                    unc,
                    self.name_map["METpt"],
                    self.name_map["METphi"],
                    self.name_map["JetPt"],
                    self.name_map["JetPhi"],
                    self.name_map["JetPt"] + "_orig",
                ),
                length=length,
                cache={},
            )

        out_parms = out.layout.parameters
        out = awkward.zip(
            out_dict, depth_limit=1, parameters=out_parms, behavior=out.behavior
        )

        return out

    def _build_type1(self, MET, corrected_jets, raw_met, corrt1jets):
        """Type-1 MET correction path — all computations are eager (no awkward.virtual)."""

        # Ensure the jets carry a raw pT field (derive it if the user did not).
        if self.name_map["ptRaw"] not in corrected_jets.fields:
            corrected_jets = _ensure_jet_raw_pt_field(corrected_jets, self.name_map)

        # --- Compute JEC factors once (reused for all variations) ---
        jet_factor_L1, jet_factor_L1L2L3 = _compute_jec_factors(
            corrected_jets, self.name_map, self.jec_L1, self.jec_L1L2L3
        )

        # --- Compute nominal Jet deltas ---
        jet_nominal_smear_factor = None
        if self.is_t1_smeared_met:

            def get_nominal_jet_smear_factor(jets):
                if "jet_energy_resolution_correction" in jets.fields:
                    return jets["jet_energy_resolution_correction"]
                jec_pt_field = self.name_map["JetPt"] + "_jec"
                if jec_pt_field not in jets.fields:
                    raise ValueError(
                        "Smeared Type-1 MET requires either a "
                        "jet_energy_resolution_correction or a JEC-only pT field"
                    )
                safe_jec_pt = awkward.where(
                    jets[jec_pt_field] != 0, jets[jec_pt_field], 1.0
                )
                return jets[self.name_map["JetPt"]] / safe_jec_pt

            jet_nominal_smear_factor = get_nominal_jet_smear_factor(corrected_jets)

        jet_deltas = _compute_jet_type1_deltas_with_factors(
            corrected_jets,
            self.name_map,
            jet_factor_L1,
            jet_factor_L1L2L3,
            pt_scale_factor=jet_nominal_smear_factor,
        )
        total_dpx = jet_deltas.delta_px
        total_dpy = jet_deltas.delta_py

        # --- Compute CorrT1METJet deltas (if provided) ---
        corrt1_factor_L1 = None
        corrt1_factor_L1L2L3 = None
        corrt1_dpx = None
        corrt1_dpy = None
        corrt1_nominal_smear_factor = None

        if corrt1jets is not None:
            corrt1_factor_L1, corrt1_factor_L1L2L3 = _compute_corrt1_jec_factors(
                corrt1jets, self.name_map, self.jec_L1, self.jec_L1L2L3
            )

            if self.is_t1_smeared_met:

                def get_corrt1_nominal_smear_factor(ct1jets):
                    field = self.name_map.get("CorrT1JetJERSmearFactor")
                    if field is not None and field in ct1jets.fields:
                        return ct1jets[field]
                    return awkward.ones_like(ct1jets[self.name_map["CorrT1JetPt"]])

                corrt1_nominal_smear_factor = get_corrt1_nominal_smear_factor(
                    corrt1jets
                )

            corrt1_deltas = _compute_corrt1_type1_deltas_with_factors(
                corrt1jets,
                self.name_map,
                corrt1_factor_L1,
                corrt1_factor_L1L2L3,
                pt_scale_factor=corrt1_nominal_smear_factor,
            )
            corrt1_dpx = corrt1_deltas.delta_px
            corrt1_dpy = corrt1_deltas.delta_py
            total_dpx = total_dpx + corrt1_dpx
            total_dpy = total_dpy + corrt1_dpy

        # --- Nominal corrected MET ---
        raw_pt = raw_met[self.name_map["RawMETpt"]]
        raw_phi = raw_met[self.name_map["RawMETphi"]]
        variation = corrected_type1_met(raw_pt, raw_phi, total_dpx, total_dpy)

        out = copy(MET)
        out[self.name_map["METpt"]] = variation.pt
        out[self.name_map["METphi"]] = variation.phi
        out[self.name_map["METpt"] + "_orig"] = raw_pt
        out[self.name_map["METphi"] + "_orig"] = raw_phi

        out_dict = {field: out[field] for field in awkward.fields(out)}

        # --- Unclustered energy systematics ---
        dx = MET[self.name_map["UnClusteredEnergyDeltaX"]]
        dy = MET[self.name_map["UnClusteredEnergyDeltaY"]]

        var_up = corrected_type1_met(
            raw_pt, raw_phi, total_dpx, total_dpy, positive=True, dx=dx, dy=dy
        )
        var_down = corrected_type1_met(
            raw_pt, raw_phi, total_dpx, total_dpy, positive=False, dx=dx, dy=dy
        )

        up_out = copy(MET)
        up_out[self.name_map["METpt"]] = var_up.pt
        up_out[self.name_map["METphi"]] = var_up.phi
        down_out = copy(MET)
        down_out[self.name_map["METpt"]] = var_down.pt
        down_out[self.name_map["METphi"]] = var_down.phi

        out_dict["MET_UnclusteredEnergy"] = awkward.zip(
            {"up": up_out, "down": down_out},
            depth_limit=1,
            with_name="METSystematic",
        )

        # --- JES/JER systematics ---
        # For JES sources with a supplied payload, evaluate the source directly
        # on both Jet and CorrT1METJet at the Type-1 full corrected pT.  This
        # matches CMSJMECalculators and avoids importing a scale factor evaluated at the
        # standard corrected-jet pT, which is not identical when a jet contains
        # a muon.  JER (and unmapped JES sources) retain the pre-built varied-pT
        # fallback.
        for unc in filter(
            lambda x: x.startswith(("JER", "JES")),
            awkward.fields(corrected_jets),
        ):
            corrt1_up_dpx = corrt1_dpx
            corrt1_up_dpy = corrt1_dpy
            corrt1_down_dpx = corrt1_dpx
            corrt1_down_dpy = corrt1_dpy

            if (
                corrt1jets is not None
                and unc.startswith("JER")
                and unc in corrt1jets.fields
            ):
                smear_field = self.name_map.get("CorrT1JetJERSmearFactor")
                if smear_field is not None:
                    up = _compute_corrt1_type1_deltas_with_factors(
                        corrt1jets,
                        self.name_map,
                        corrt1_factor_L1,
                        corrt1_factor_L1L2L3,
                        pt_scale_factor=corrt1jets[unc].up[smear_field],
                    )
                    down = _compute_corrt1_type1_deltas_with_factors(
                        corrt1jets,
                        self.name_map,
                        corrt1_factor_L1,
                        corrt1_factor_L1L2L3,
                        pt_scale_factor=corrt1jets[unc].down[smear_field],
                    )
                    corrt1_up_dpx = up.delta_px
                    corrt1_up_dpy = up.delta_py
                    corrt1_down_dpx = down.delta_px
                    corrt1_down_dpy = down.delta_py

            jes_uncertainty = self.jes_uncertainties.get(unc)
            if corrt1jets is not None and jes_uncertainty is not None:
                corrt1_jes = _compute_type1_jes_deltas_with_factors(
                    corrt1jets,
                    self.name_map,
                    corrt1_factor_L1,
                    corrt1_factor_L1L2L3,
                    jes_uncertainty,
                    nominal_smear_factor=corrt1_nominal_smear_factor,
                    is_corrt1=True,
                )
                corrt1_up_dpx = corrt1_jes.up_delta_px
                corrt1_up_dpy = corrt1_jes.up_delta_py
                corrt1_down_dpx = corrt1_jes.down_delta_px
                corrt1_down_dpy = corrt1_jes.down_delta_py

            if jes_uncertainty is not None:
                # Exact CMSJMECalculators JES propagation for ordinary jets.
                jet_jes = _compute_type1_jes_deltas_with_factors(
                    corrected_jets,
                    self.name_map,
                    jet_factor_L1,
                    jet_factor_L1L2L3,
                    jes_uncertainty,
                    nominal_smear_factor=jet_nominal_smear_factor,
                )
                up_total_dpx = jet_jes.up_delta_px
                up_total_dpy = jet_jes.up_delta_py
                down_total_dpx = jet_jes.down_delta_px
                down_total_dpy = jet_jes.down_delta_py
            else:
                # Fallback for JER or JES sources for which no direct
                # uncertainty payload was supplied.
                nominal_pt = corrected_jets[self.name_map["JetPt"]]
                up_pt = corrected_jets[unc].up[self.name_map["JetPt"]]
                down_pt = corrected_jets[unc].down[self.name_map["JetPt"]]

                reference_pt = nominal_pt
                if self.is_t1_smeared_met:
                    jec_pt_field = self.name_map["JetPt"] + "_jec"
                    if jec_pt_field in corrected_jets.fields:
                        reference_pt = corrected_jets[jec_pt_field]
                safe_reference = awkward.where(reference_pt != 0, reference_pt, 1.0)
                scale_up = up_pt / safe_reference
                scale_down = down_pt / safe_reference

                up_deltas = _compute_jet_type1_deltas_with_factors(
                    corrected_jets,
                    self.name_map,
                    jet_factor_L1,
                    jet_factor_L1L2L3,
                    pt_scale_factor=scale_up,
                )
                down_deltas = _compute_jet_type1_deltas_with_factors(
                    corrected_jets,
                    self.name_map,
                    jet_factor_L1,
                    jet_factor_L1L2L3,
                    pt_scale_factor=scale_down,
                )

                up_total_dpx = up_deltas.delta_px
                up_total_dpy = up_deltas.delta_py
                down_total_dpx = down_deltas.delta_px
                down_total_dpy = down_deltas.delta_py

            if corrt1_up_dpx is not None:
                up_total_dpx = up_total_dpx + corrt1_up_dpx
                up_total_dpy = up_total_dpy + corrt1_up_dpy
                down_total_dpx = down_total_dpx + corrt1_down_dpx
                down_total_dpy = down_total_dpy + corrt1_down_dpy

            unc_var_up = corrected_type1_met(
                raw_pt, raw_phi, up_total_dpx, up_total_dpy
            )
            unc_var_down = corrected_type1_met(
                raw_pt, raw_phi, down_total_dpx, down_total_dpy
            )

            unc_up_out = copy(MET)
            unc_up_out[self.name_map["METpt"]] = unc_var_up.pt
            unc_up_out[self.name_map["METphi"]] = unc_var_up.phi
            unc_down_out = copy(MET)
            unc_down_out[self.name_map["METpt"]] = unc_var_down.pt
            unc_down_out[self.name_map["METphi"]] = unc_var_down.phi

            out_dict[unc] = awkward.zip(
                {"up": unc_up_out, "down": unc_down_out},
                depth_limit=1,
                with_name="METSystematic",
            )

        out_parms = out.layout.parameters
        out = awkward.zip(
            out_dict, depth_limit=1, parameters=out_parms, behavior=out.behavior
        )

        return out

    def uncertainties(self):
        return ["MET_UnclusteredEnergy"]
