import os.path as osp

import awkward as ak
import numba
import numpy as np
import pytest
from numpy.testing import assert_allclose

from coffea.nanoevents import NanoAODSchema, NanoEventsFactory
from coffea.nanoevents.methods import vector

ATOL = 1e-8


def assert_record_arrays_equal(a, b, check_type=False):
    if check_type:
        assert type(a) is type(b)
    assert ak.fields(a) == ak.fields(b)
    assert all(ak.all(ak.isclose(a[f], b[f])) for f in ak.fields(a))


def assert_awkward_allclose(actual, desired):
    flat_actual = ak.flatten(actual, axis=None)
    flat_desired = ak.flatten(desired, axis=None)
    # we should check None values, but not used in these tests
    assert_allclose(flat_actual, flat_desired)


def test_two_vector():
    a = ak.zip(
        {"x": [[1, 2], [], [3], [4]], "y": [[5, 6], [], [7], [8]]},
        with_name="TwoVector",
        behavior=vector.behavior,
    )
    b = ak.zip(
        {"x": [[11, 12], [], [13], [14]], "y": [[15, 16], [], [17], [18]]},
        with_name="TwoVector",
        behavior=vector.behavior,
    )

    assert_record_arrays_equal(
        -a, ak.zip({"x": [[-1, -2], [], [-3], [-4]], "y": [[-5, -6], [], [-7], [-8]]})
    )

    assert_record_arrays_equal(
        a + b,
        ak.zip({"x": [[12, 14], [], [16], [18]], "y": [[20, 22], [], [24], [26]]}),
    )
    assert_record_arrays_equal(
        a - b,
        ak.zip(
            {"x": [[-10, -10], [], [-10], [-10]], "y": [[-10, -10], [], [-10], [-10]]}
        ),
    )

    assert_record_arrays_equal(
        a * 2, ak.zip({"x": [[2, 4], [], [6], [8]], "y": [[10, 12], [], [14], [16]]})
    )
    assert_record_arrays_equal(
        a / 2,
        ak.zip({"x": [[0.5, 1], [], [1.5], [2]], "y": [[2.5, 3], [], [3.5], [4]]}),
    )

    assert_awkward_allclose(a.dot(b), ak.Array([[86, 120], [], [158], [200]]))
    assert_awkward_allclose(b.dot(a), ak.Array([[86, 120], [], [158], [200]]))

    assert isinstance(a.unit(), vector.TwoVector)
    assert ak.all(abs(a.unit().r - 1) < ATOL)
    assert ak.all(abs(a.unit().phi - a.phi) < ATOL)


def test_polar_two_vector():
    a = ak.zip(
        {
            "rho": [[1, 2], [], [3], [4]],
            "phi": [[0.3, 0.4], [], [0.5], [0.6]],
        },
        with_name="PolarTwoVector",
        behavior=vector.behavior,
    )

    assert_record_arrays_equal(
        a * 2,
        ak.zip({"rho": [[2, 4], [], [6], [8]], "phi": [[0.3, 0.4], [], [0.5], [0.6]]}),
    )
    assert ak.all((a * (-2)).rho == [[2, 4], [], [6], [8]])
    assert ak.all(
        (a * (-2)).phi
        - ak.Array(
            [[-2.8415926535, -2.7415926535], [], [-2.6415926535], [-2.5415926535]]
        )
        < ATOL
    )
    assert_record_arrays_equal(
        a / 2,
        ak.zip(
            {"rho": [[0.5, 1], [], [1.5], [2]], "phi": [[0.3, 0.4], [], [0.5], [0.6]]}
        ),
    )

    assert ak.all(abs((-a).x + a.x) < ATOL)
    assert ak.all(abs((-a).y + a.y) < ATOL)
    assert_record_arrays_equal(a * (-1), -a)

    assert ak.all(ak.isclose(a.unit().rho, 1))
    assert ak.all(ak.isclose(a.unit().phi, a.phi))


def test_three_vector():
    a = ak.zip(
        {
            "x": [[1, 2], [], [3], [4]],
            "y": [[5, 6], [], [7], [8]],
            "z": [[9, 10], [], [11], [12]],
        },
        with_name="ThreeVector",
        behavior=vector.behavior,
    )
    b = ak.zip(
        {
            "x": [[4, 1], [], [10], [11]],
            "y": [[17, 7], [], [11], [6]],
            "z": [[9, 11], [], [5], [16]],
        },
        with_name="ThreeVector",
        behavior=vector.behavior,
    )

    assert_record_arrays_equal(
        -a,
        ak.zip(
            {
                "x": [[-1, -2], [], [-3], [-4]],
                "y": [[-5, -6], [], [-7], [-8]],
                "z": [[-9, -10], [], [-11], [-12]],
            }
        ),
    )

    assert_record_arrays_equal(
        a + b,
        ak.zip(
            {
                "x": [[5, 3], [], [13], [15]],
                "y": [[22, 13], [], [18], [14]],
                "z": [[18, 21], [], [16], [28]],
            }
        ),
    )
    assert_record_arrays_equal(
        a - b,
        ak.zip(
            {
                "x": [[-3, 1], [], [-7], [-7]],
                "y": [[-12, -1], [], [-4], [2]],
                "z": [[0, -1], [], [6], [-4]],
            }
        ),
    )
    assert_record_arrays_equal(
        b - a,
        ak.zip(
            {
                "x": [[3, -1], [], [7], [7]],
                "y": [[12, 1], [], [4], [-2]],
                "z": [[0, 1], [], [-6], [4]],
            }
        ),
    )

    assert_record_arrays_equal(
        a * 2,
        ak.zip(
            {
                "x": [[2, 4], [], [6], [8]],
                "y": [[10, 12], [], [14], [16]],
                "z": [[18, 20], [], [22], [24]],
            }
        ),
    )
    assert_record_arrays_equal(
        a / 2,
        ak.zip(
            {
                "x": [[0.5, 1], [], [1.5], [2]],
                "y": [[2.5, 3], [], [3.5], [4]],
                "z": [[4.5, 5], [], [5.5], [6]],
            }
        ),
    )

    assert ak.all(a.dot(b) == ak.Array([[170, 154], [], [162], [284]]))
    assert ak.all(b.dot(a) == ak.Array([[170, 154], [], [162], [284]]))

    assert_record_arrays_equal(
        a.cross(b),
        ak.zip(
            {
                "x": [[-108, -4], [], [-86], [56]],
                "y": [[27, -12], [], [95], [68]],
                "z": [[-3, 8], [], [-37], [-64]],
            }
        ),
    )
    assert_record_arrays_equal(
        b.cross(a),
        ak.zip(
            {
                "x": [[108, 4], [], [86], [-56]],
                "y": [[-27, 12], [], [-95], [-68]],
                "z": [[3, -8], [], [37], [64]],
            }
        ),
    )

    assert isinstance(a.unit(), vector.ThreeVector)
    assert ak.all(abs(a.unit().p - 1) < ATOL)
    assert ak.all(abs(a.unit().theta - a.theta) < ATOL)
    assert ak.all(abs(a.unit().phi - a.phi) < ATOL)

    # (3, 4, 12) has rho=5 and p=13; unit() normalizes by the 3D magnitude p.
    c = ak.zip(
        {"x": [3.0], "y": [4.0], "z": [12.0]},
        with_name="ThreeVector",
        behavior=vector.behavior,
    )
    assert ak.all(abs(c.unit().p - 1) < ATOL)
    assert ak.all(abs(c.unit().x - 3.0 / 13.0) < ATOL)
    assert ak.all(abs(c.unit().y - 4.0 / 13.0) < ATOL)
    assert ak.all(abs(c.unit().z - 12.0 / 13.0) < ATOL)


def test_spherical_three_vector():
    a = ak.zip(
        {
            "rho": [[1.0, 2.0], [], [3.0], [4.0]],
            "theta": [[1.2, 0.7], [], [1.8], [1.9]],
            "phi": [[0.3, 0.4], [], [0.5], [0.6]],
        },
        with_name="SphericalThreeVector",
        behavior=vector.behavior,
    )

    assert ak.all(abs((-a).x + a.x) < ATOL)
    assert ak.all(abs((-a).y + a.y) < ATOL)
    assert ak.all(abs((-a).z + a.z) < ATOL)
    assert_record_arrays_equal(a * (-1), -a, check_type=True)

    assert ak.all(abs(a.unit().p - 1) < ATOL)
    assert ak.all(abs(a.unit().theta - a.theta) < ATOL)
    assert ak.all(abs(a.unit().phi - a.phi) < ATOL)


def test_lorentz_vector():
    a = ak.zip(
        {
            "x": [[1, 2], [], [3], [4]],
            "y": [[5, 6], [], [7], [8]],
            "z": [[9, 10], [], [11], [12]],
            "t": [[50, 51], [], [52], [53]],
        },
        with_name="LorentzVector",
        behavior=vector.behavior,
    )
    b = ak.zip(
        {
            "x": [[4, 1], [], [10], [11]],
            "y": [[17, 7], [], [11], [6]],
            "z": [[9, 11], [], [5], [16]],
            "t": [[60, 61], [], [62], [63]],
        },
        with_name="LorentzVector",
        behavior=vector.behavior,
    )

    assert_record_arrays_equal(
        -a,
        ak.zip(
            {
                "x": [[-1, -2], [], [-3], [-4]],
                "y": [[-5, -6], [], [-7], [-8]],
                "z": [[-9, -10], [], [-11], [-12]],
                "t": [[-50, -51], [], [-52], [-53]],
            }
        ),
    )

    assert_record_arrays_equal(
        a + b,
        ak.zip(
            {
                "x": [[5, 3], [], [13], [15]],
                "y": [[22, 13], [], [18], [14]],
                "z": [[18, 21], [], [16], [28]],
                "t": [[110, 112], [], [114], [116]],
            }
        ),
    )
    assert_record_arrays_equal(
        a - b,
        ak.zip(
            {
                "x": [[-3, 1], [], [-7], [-7]],
                "y": [[-12, -1], [], [-4], [2]],
                "z": [[0, -1], [], [6], [-4]],
                "t": [[-10, -10], [], [-10], [-10]],
            }
        ),
    )

    assert_record_arrays_equal(
        a * 2,
        ak.zip(
            {
                "x": [[2, 4], [], [6], [8]],
                "y": [[10, 12], [], [14], [16]],
                "z": [[18, 20], [], [22], [24]],
                "t": [[100, 102], [], [104], [106]],
            }
        ),
    )
    assert_record_arrays_equal(
        a / 2,
        ak.zip(
            {
                "x": [[0.5, 1], [], [1.5], [2]],
                "y": [[2.5, 3], [], [3.5], [4]],
                "z": [[4.5, 5], [], [5.5], [6]],
                "t": [[25, 25.5], [], [26], [26.5]],
            }
        ),
    )

    assert_record_arrays_equal(
        a.pvec,
        ak.zip(
            {
                "x": [[1, 2], [], [3], [4]],
                "y": [[5, 6], [], [7], [8]],
                "z": [[9, 10], [], [11], [12]],
            }
        ),
    )

    assert isinstance(a.unit(), vector.LorentzVector)
    assert ak.all(abs(a.unit().tau - 1) < ATOL)
    assert ak.all(abs(a.unit().eta - a.eta) < ATOL)
    assert ak.all(abs(a.unit().phi - a.phi) < ATOL)

    boosted = a.boost(-a.boostvec)
    assert ak.all(abs(boosted.x) < ATOL)
    assert ak.all(abs(boosted.y) < ATOL)
    assert ak.all(abs(boosted.z) < ATOL)


def test_pt_eta_phi_m_lorentz_vector():
    a = ak.zip(
        {
            "pt": [[1, 2], [], [3], [4]],
            "eta": [[1.2, 1.4], [], [1.6], [3.4]],
            "phi": [[0.3, 0.4], [], [0.5], [0.6]],
            "mass": [[0.5, 0.9], [], [1.3], [4.5]],
        },
        with_name="PtEtaPhiMLorentzVector",
        behavior=vector.behavior,
    )
    a = ak.Array(a, behavior=vector.behavior)

    assert ak.all((a * (-2)).pt == ak.Array([[2, 4], [], [6], [8]]))
    assert ak.all(
        (a * (-2)).theta
        - ak.Array(
            [[2.556488570968, 2.65804615357], [], [2.74315571762], [3.07487087733]]
        )
        < ATOL
    )
    assert ak.all(
        (a * (-2)).phi
        - ak.Array(
            [[-2.8415926535, -2.7415926535], [], [-2.6415926535], [-2.5415926535]]
        )
        < ATOL
    )
    assert_record_arrays_equal(
        a / 2,
        ak.zip(
            {
                "pt": [[0.5, 1], [], [1.5], [2]],
                "eta": [[1.2, 1.4], [], [1.6], [3.4]],
                "phi": [[0.3, 0.4], [], [0.5], [0.6]],
                "mass": [[0.25, 0.45], [], [0.65], [2.25]],
            }
        ),
    )
    assert_record_arrays_equal(a * (-1), -a, check_type=True)

    assert ak.all(abs(a.unit().mass - 1) < ATOL)
    assert ak.all(abs(a.unit().eta - a.eta) < ATOL)

    boosted = a.boost(-a.boostvec)
    assert ak.all(abs(boosted.x) < ATOL)
    assert ak.all(abs(boosted.y) < ATOL)
    assert ak.all(abs(boosted.z) < ATOL)


def test_pt_eta_phi_e_lorentz_vector():
    a = ak.zip(
        {
            "pt": [[1, 2], [], [3], [4]],
            "eta": [[1.2, 1.4], [], [1.6], [3.4]],
            "phi": [[0.3, 0.4], [], [0.5], [0.6]],
            "energy": [[50, 51], [], [52], [60]],
        },
        with_name="PtEtaPhiELorentzVector",
        behavior=vector.behavior,
    )

    assert ak.all((a * (-2)).pt == ak.Array([[2, 4], [], [6], [8]]))
    assert ak.all(
        (a * (-2)).theta
        - ak.Array(
            [[2.556488570968, 2.65804615357], [], [2.74315571762], [3.07487087733]]
        )
        < ATOL
    )
    assert ak.all(
        (a * (-2)).phi
        - ak.Array(
            [[-2.8415926535, -2.7415926535], [], [-2.6415926535], [-2.5415926535]]
        )
        < ATOL
    )
    assert_record_arrays_equal(
        a / 2,
        ak.zip(
            {
                "pt": [[0.5, 1], [], [1.5], [2]],
                "eta": [[1.2, 1.4], [], [1.6], [3.4]],
                "phi": [[0.3, 0.4], [], [0.5], [0.6]],
                "energy": [[25, 25.5], [], [26], [30]],
            }
        ),
    )
    assert_record_arrays_equal(a * (-1), -a, check_type=True)

    boosted = a.boost(-a.boostvec)
    assert ak.all(abs(boosted.x) < ATOL)
    assert ak.all(abs(boosted.y) < ATOL)
    assert ak.all(abs(boosted.z) < ATOL)


@pytest.mark.parametrize("a_dtype", ["i4", "f4", "f8"])
@pytest.mark.parametrize("b_dtype", ["i4", "f4", "f8"])
def test_lorentz_vector_numba(a_dtype, b_dtype):
    a = ak.zip(
        {
            "x": np.array([1, 2, 3, 4], dtype=a_dtype),
            "y": np.array([5, 6, 7, 8], dtype=a_dtype),
            "z": np.array([9, 10, 11, 12], dtype=a_dtype),
            "t": np.array([50, 51, 52, 53], dtype=b_dtype),  # b on purpose
        },
        with_name="LorentzVector",
        behavior=vector.behavior,
    )
    b = ak.zip(
        {
            "x": np.array([4, 1, 10, 11], dtype=b_dtype),
            "y": np.array([17, 7, 11, 6], dtype=b_dtype),
            "z": np.array([9, 11, 5, 16], dtype=b_dtype),
            "t": np.array([60, 61, 62, 63], dtype=b_dtype),
        },
        with_name="LorentzVector",
        behavior=vector.behavior,
    )
    assert pytest.approx(a.mass) == [
        48.91829923454004,
        49.60846701924985,
        50.24937810560445,
        50.84289527554464,
    ]
    assert pytest.approx((a + b).mass) == [
        106.14612569472331,
        109.20164833920778,
        110.66616465749593,
        110.68423555321688,
    ]

    computed_dphi = a.delta_phi(b).to_numpy()

    assert pytest.approx(computed_dphi, abs=1e-6) == np.array(
        [
            0.03369510734601633,
            -0.1798534997924781,
            0.33292327383538156,
            0.6078019961139605,
        ],
        dtype=computed_dphi.dtype,
    )


@pytest.mark.parametrize(
    "lcoord", ["LorentzVector", "PtEtaPhiMLorentzVector", "PtEtaPhiELorentzVector"]
)
@pytest.mark.parametrize("threecoord", ["ThreeVector", "SphericalThreeVector"])
@pytest.mark.parametrize("twocoord", ["TwoVector", "PolarTwoVector"])
def test_inherited_method_transpose(lcoord, threecoord, twocoord):
    if lcoord == "LorentzVector":
        a = ak.zip(
            {
                "x": [10.0, 20.0, 30.0],
                "y": [-10.0, 20.0, 30.0],
                "z": [5.0, 10.0, 15.0],
                "t": [16.0, 31.0, 46.0],
            },
            with_name=lcoord,
            behavior=vector.behavior,
        )
    elif lcoord == "PtEtaPhiMLorentzVector":
        a = ak.zip(
            {
                "pt": [10.0, 20.0, 30.0],
                "eta": [0.0, 1.1, 2.2],
                "phi": [0.1, 0.9, -1.1],
                "mass": [1.0, 1.0, 1.0],
            },
            with_name=lcoord,
            behavior=vector.behavior,
        )
    elif lcoord == "PtEtaPhiELorentzVector":
        a = ak.zip(
            {
                "pt": [10.0, 20.0, 30.0],
                "eta": [0.0, 1.1, 2.2],
                "phi": [0.1, 0.9, -1.1],
                "energy": [11.0, 21.0, 31.0],
            },
            with_name=lcoord,
            behavior=vector.behavior,
        )
    if threecoord == "ThreeVector":
        b = ak.zip(
            {
                "x": [-10.0, 20.0, -30.0],
                "y": [-10.0, -20.0, 30.0],
                "z": [5.0, -10.0, 15.0],
            },
            with_name=threecoord,
            behavior=vector.behavior,
        )
    elif threecoord == "SphericalThreeVector":
        b = ak.zip(
            {
                "rho": [10.0, 20.0, 30.0],
                "theta": [0.3, 0.6, 1.1],
                "phi": [-3.0, 1.1, 0.2],
            },
            with_name=threecoord,
            behavior=vector.behavior,
        )
    if twocoord == "TwoVector":
        c = ak.zip(
            {"x": [-10.0, 13.0, 15.0], "y": [12.0, -4.0, 41.0]},
            with_name=twocoord,
            behavior=vector.behavior,
        )
    elif twocoord == "PolarTwoVector":
        c = ak.zip(
            {"rho": [-10.0, 13.0, 15.0], "phi": [1.22, -1.0, 1.0]},
            with_name=twocoord,
            behavior=vector.behavior,
        )

    assert_record_arrays_equal(a.like(b) + b, b + a.like(b), check_type=True)
    assert_record_arrays_equal(a.like(c) + c, c + a.like(c), check_type=True)
    assert_record_arrays_equal(b.like(c) + c, c + b.like(c), check_type=True)

    with pytest.raises(TypeError):
        a + b == b + a
    with pytest.raises(TypeError):
        a + c == c + a
    with pytest.raises(TypeError):
        b + c == c + b

    assert_allclose(a.delta_phi(b), -b.delta_phi(a))
    assert_allclose(a.delta_phi(c), -c.delta_phi(a))
    assert_allclose(b.delta_phi(c), -c.delta_phi(b))

    assert_record_arrays_equal((a.like(b) - b), -(b - a.like(b)), check_type=True)
    assert_record_arrays_equal((a.like(c) - c), -(c - a.like(c)), check_type=True)
    assert_record_arrays_equal((b.like(c) - c), -(c - b.like(c)), check_type=True)

    with pytest.raises(TypeError):
        a - b == -(b - a)
    with pytest.raises(TypeError):
        a - c == -(c - a)
    with pytest.raises(TypeError):
        b - c == -(c - b)


@pytest.mark.parametrize("optimization_enabled", [True, False])
def test_dask_metric_table_and_nearest(optimization_enabled):
    pytest.importorskip("dask_awkward")
    import dask

    from coffea.nanoevents import NanoEventsFactory

    with dask.config.set({"awkward.optimization.enabled": optimization_enabled}):
        eagerevents = NanoEventsFactory.from_root(
            {"tests/samples/nano_dy.root": "Events"},
            mode="eager",
        ).events()

        daskevents = NanoEventsFactory.from_root(
            {"tests/samples/nano_dy.root": "Events"},
            mode="dask",
        ).events()

        mval_eager, (a_eager, b_eager) = eagerevents.Electron.metric_table(
            eagerevents.TrigObj, return_combinations=True
        )
        mval_dask, (a_dask, b_dask) = dask.compute(
            *daskevents.Electron.metric_table(
                daskevents.TrigObj, return_combinations=True
            )
        )
        assert ak.array_equal(mval_eager, mval_dask)
        assert ak.array_equal(a_eager, a_dask)
        assert ak.array_equal(b_eager, b_dask)

        out_eager, metric_eager = eagerevents.Electron.nearest(
            eagerevents.TrigObj, return_metric=True
        )
        out_dask, metric_dask = dask.compute(
            *daskevents.Electron.nearest(daskevents.TrigObj, return_metric=True)
        )
        assert ak.array_equal(out_eager, out_dask)
        assert ak.array_equal(metric_eager, metric_dask)

        out_eager_thresh, metric_eager_thresh = eagerevents.Electron.nearest(
            eagerevents.TrigObj, return_metric=True, threshold=0.4
        )
        out_dask_thresh, metric_dask_thresh = dask.compute(
            *daskevents.Electron.nearest(
                daskevents.TrigObj, return_metric=True, threshold=0.4
            )
        )
        assert ak.array_equal(out_eager_thresh, out_dask_thresh)
        assert ak.array_equal(metric_eager_thresh, metric_dask_thresh)


@pytest.mark.parametrize("optimization_enabled", [True, False])
def test_photon_zero_mass_charge(optimization_enabled):
    pytest.importorskip("dask_awkward")
    import dask

    from coffea.nanoevents import NanoEventsFactory

    with dask.config.set({"awkward.optimization.enabled": optimization_enabled}):
        eagerevents = NanoEventsFactory.from_root(
            {"tests/samples/nano_dy.root": "Events"},
            mode="eager",
        ).events()

        daskevents = NanoEventsFactory.from_root(
            {"tests/samples/nano_dy.root": "Events"},
            mode="dask",
        ).events()

        np.testing.assert_allclose(ak.flatten(eagerevents.Photon.mass), 0.0, atol=1e-5)
        np.testing.assert_allclose(
            ak.flatten(daskevents.Photon.mass).compute(), 0.0, atol=1e-5
        )
        np.testing.assert_allclose(
            ak.flatten(eagerevents.Photon.charge), 0.0, atol=1e-5
        )
        np.testing.assert_allclose(
            ak.flatten(daskevents.Photon.charge).compute(), 0.0, atol=1e-5
        )

        eagerdiphotonevents = eagerevents[ak.num(eagerevents.Photon) == 2]
        daskdiphotonevents = daskevents[ak.num(daskevents.Photon) == 2]
        eagerdiphotons = ak.zip(
            {
                "tag": eagerdiphotonevents.Photon[:, 0],
                "probe": eagerdiphotonevents.Photon[:, 1],
            }
        )
        daskdiphotons = ak.zip(
            {
                "tag": daskdiphotonevents.Photon[:, 0],
                "probe": daskdiphotonevents.Photon[:, 1],
            }
        )
        eagerdiphotons["mass"] = (eagerdiphotons.tag + eagerdiphotons.probe).mass
        daskdiphotons["mass"] = (daskdiphotons.tag + daskdiphotons.probe).mass
        eagermll = np.sqrt(
            2
            * eagerdiphotons.tag.pt
            * eagerdiphotons.probe.pt
            * (
                np.cosh(eagerdiphotons.tag.eta - eagerdiphotons.probe.eta)
                - np.cos(eagerdiphotons.tag.phi - eagerdiphotons.probe.phi)
            )
        )
        daskmll = np.sqrt(
            2
            * daskdiphotons.tag.pt
            * daskdiphotons.probe.pt
            * (
                np.cosh(daskdiphotons.tag.eta - daskdiphotons.probe.eta)
                - np.cos(daskdiphotons.tag.phi - daskdiphotons.probe.phi)
            )
        )
        assert ak.almost_equal(eagerdiphotons["mass"], eagermll, check_parameters=False)
        assert ak.almost_equal(
            daskdiphotons["mass"].compute(), daskmll.compute(), check_parameters=False
        )
        assert ak.almost_equal(eagerdiphotons["mass"], daskdiphotons["mass"].compute())


def test_awkward_validation():
    from coffea.nanoevents.methods import candidate, vector

    # ---- vector.TwoVector ----
    # valid: cartesian
    ak.zip(
        {"x": [1.0], "y": [2.0]},
        with_name="TwoVector",
        behavior=vector.behavior,
    )
    # valid: momentum cartesian
    ak.zip(
        {"px": [1.0], "py": [2.0]},
        with_name="TwoVector",
        behavior=vector.behavior,
    )
    # valid: polar
    ak.zip(
        {"rho": [1.0], "phi": [0.1]},
        with_name="TwoVector",
        behavior=vector.behavior,
    )
    # valid: momentum polar
    ak.zip(
        {"pt": [1.0], "phi": [0.1]},
        with_name="TwoVector",
        behavior=vector.behavior,
    )
    # invalid: missing y
    with pytest.raises(ValueError, match="azimuthal"):
        ak.zip(
            {"x": [1.0]},
            with_name="TwoVector",
            behavior=vector.behavior,
        )
    # invalid: only phi
    with pytest.raises(ValueError, match="azimuthal"):
        ak.zip(
            {"phi": [0.1]},
            with_name="TwoVector",
            behavior=vector.behavior,
        )
    # invalid: duplicate x-component alias (x and px)
    with pytest.raises(ValueError, match="x-component"):
        ak.zip(
            {"x": [1.0], "px": [1.0], "y": [2.0]},
            with_name="TwoVector",
            behavior=vector.behavior,
        )
    # invalid: duplicate azimuthal-radial alias (rho and pt)
    with pytest.raises(ValueError, match="azimuthal radial"):
        ak.zip(
            {"rho": [1.0], "pt": [1.0], "phi": [0.1]},
            with_name="TwoVector",
            behavior=vector.behavior,
        )
    # invalid: mixed cartesian and polar azimuthal coordinates
    with pytest.raises(
        ValueError, match="conflicting azimuthal coordinate representations"
    ):
        ak.zip(
            {"x": [1.0], "y": [2.0], "phi": [0.1]},
            with_name="TwoVector",
            behavior=vector.behavior,
        )

    # ---- vector.PolarTwoVector (inherits TwoVector validation) ----
    ak.zip(
        {"rho": [1.0], "phi": [0.1]},
        with_name="PolarTwoVector",
        behavior=vector.behavior,
    )
    with pytest.raises(ValueError, match="azimuthal"):
        ak.zip(
            {"rho": [1.0]},
            with_name="PolarTwoVector",
            behavior=vector.behavior,
        )

    # ---- vector.ThreeVector ----
    # valid: cartesian
    ak.zip(
        {"x": [1.0], "y": [2.0], "z": [3.0]},
        with_name="ThreeVector",
        behavior=vector.behavior,
    )
    # valid: polar + eta
    ak.zip(
        {"pt": [1.0], "phi": [0.1], "eta": [0.5]},
        with_name="ThreeVector",
        behavior=vector.behavior,
    )
    # valid: polar + theta
    ak.zip(
        {"rho": [1.0], "phi": [0.1], "theta": [0.5]},
        with_name="ThreeVector",
        behavior=vector.behavior,
    )
    # invalid: missing longitudinal
    with pytest.raises(ValueError, match="longitudinal"):
        ak.zip(
            {"x": [1.0], "y": [2.0]},
            with_name="ThreeVector",
            behavior=vector.behavior,
        )
    # invalid: missing azimuthal
    with pytest.raises(ValueError, match="azimuthal"):
        ak.zip(
            {"z": [1.0]},
            with_name="ThreeVector",
            behavior=vector.behavior,
        )
    # invalid: duplicate z-component alias (z and pz)
    with pytest.raises(ValueError, match="z-component"):
        ak.zip(
            {"x": [1.0], "y": [2.0], "z": [3.0], "pz": [3.0]},
            with_name="ThreeVector",
            behavior=vector.behavior,
        )
    # invalid: more than one longitudinal coordinate
    with pytest.raises(
        ValueError, match="conflicting longitudinal coordinate representations"
    ):
        ak.zip(
            {"x": [1.0], "y": [2.0], "theta": [0.5], "eta": [0.1]},
            with_name="ThreeVector",
            behavior=vector.behavior,
        )
    with pytest.raises(
        ValueError, match="conflicting longitudinal coordinate representations"
    ):
        ak.zip(
            {"pt": [1.0], "phi": [0.1], "z": [3.0], "eta": [0.1]},
            with_name="ThreeVector",
            behavior=vector.behavior,
        )

    # ---- vector.SphericalThreeVector (inherits ThreeVector validation) ----
    ak.zip(
        {"rho": [1.0], "theta": [0.5], "phi": [0.1]},
        with_name="SphericalThreeVector",
        behavior=vector.behavior,
    )
    with pytest.raises(ValueError, match="longitudinal"):
        ak.zip(
            {"rho": [1.0], "phi": [0.1]},
            with_name="SphericalThreeVector",
            behavior=vector.behavior,
        )

    # ---- vector.LorentzVector ----
    # valid: full cartesian
    ak.zip(
        {"x": [1.0], "y": [2.0], "z": [3.0], "t": [4.0]},
        with_name="LorentzVector",
        behavior=vector.behavior,
    )
    # valid: momentum-style with energy
    ak.zip(
        {"px": [1.0], "py": [2.0], "pz": [3.0], "energy": [4.0]},
        with_name="LorentzVector",
        behavior=vector.behavior,
    )
    # valid: pt/eta/phi/mass
    ak.zip(
        {"pt": [1.0], "eta": [0.5], "phi": [0.1], "mass": [0.0]},
        with_name="LorentzVector",
        behavior=vector.behavior,
    )
    # invalid: missing temporal
    with pytest.raises(ValueError, match="temporal"):
        ak.zip(
            {"x": [1.0], "y": [2.0], "z": [3.0]},
            with_name="LorentzVector",
            behavior=vector.behavior,
        )
    # invalid: missing longitudinal and temporal
    with pytest.raises(
        ValueError, match="longitudinal.*temporal|temporal.*longitudinal"
    ):
        ak.zip(
            {"pt": [1.0], "phi": [0.1]},
            with_name="LorentzVector",
            behavior=vector.behavior,
        )
    # invalid: duplicate temporal alias (E and energy)
    with pytest.raises(ValueError, match="temporal"):
        ak.zip(
            {"x": [1.0], "y": [2.0], "z": [3.0], "E": [4.0], "energy": [4.0]},
            with_name="LorentzVector",
            behavior=vector.behavior,
        )
    # invalid: duplicate temporal alias (mass and M)
    with pytest.raises(ValueError, match="temporal"):
        ak.zip(
            {"pt": [1.0], "eta": [0.5], "phi": [0.1], "mass": [1.0], "M": [1.0]},
            with_name="LorentzVector",
            behavior=vector.behavior,
        )
    # invalid: duplicate temporal alias across energy-like and mass-like names
    with pytest.raises(ValueError, match="temporal"):
        ak.zip(
            {"pt": [1.0], "eta": [0.5], "phi": [0.1], "mass": [1.0], "energy": [4.0]},
            with_name="LorentzVector",
            behavior=vector.behavior,
        )
    # invalid: more than one longitudinal coordinate
    with pytest.raises(
        ValueError, match="conflicting longitudinal coordinate representations"
    ):
        ak.zip(
            {"x": [1.0], "y": [2.0], "z": [3.0], "eta": [0.5], "t": [4.0]},
            with_name="LorentzVector",
            behavior=vector.behavior,
        )

    # ---- vector.PtEtaPhiMLorentzVector (inherits LorentzVector) ----
    ak.zip(
        {"pt": [1.0], "eta": [0.5], "phi": [0.1], "mass": [0.0]},
        with_name="PtEtaPhiMLorentzVector",
        behavior=vector.behavior,
    )
    with pytest.raises(ValueError, match="temporal"):
        ak.zip(
            {"pt": [1.0], "eta": [0.5], "phi": [0.1]},
            with_name="PtEtaPhiMLorentzVector",
            behavior=vector.behavior,
        )

    # ---- vector.PtEtaPhiELorentzVector (inherits LorentzVector) ----
    ak.zip(
        {"pt": [1.0], "eta": [0.5], "phi": [0.1], "energy": [4.0]},
        with_name="PtEtaPhiELorentzVector",
        behavior=vector.behavior,
    )
    with pytest.raises(ValueError, match="azimuthal"):
        ak.zip(
            {"eta": [0.5], "energy": [4.0]},
            with_name="PtEtaPhiELorentzVector",
            behavior=vector.behavior,
        )
    with pytest.raises(ValueError, match="temporal"):
        ak.zip(
            {"pt": [1.0], "eta": [0.5], "phi": [0.1]},
            with_name="PtEtaPhiELorentzVector",
            behavior=vector.behavior,
        )

    # ---- candidate.Candidate (charge + LorentzVector super-chain) ----
    ak.zip(
        {"x": [1.0], "y": [2.0], "z": [3.0], "t": [4.0], "charge": [1]},
        with_name="Candidate",
        behavior=candidate.behavior,
    )
    # invalid: missing charge
    with pytest.raises(ValueError, match="charge"):
        ak.zip(
            {"x": [1.0], "y": [2.0], "z": [3.0], "t": [4.0]},
            with_name="Candidate",
            behavior=candidate.behavior,
        )
    # invalid: charge present but missing temporal -> super-chain fires LorentzVector error
    with pytest.raises(ValueError, match="temporal"):
        ak.zip(
            {"x": [1.0], "y": [2.0], "z": [3.0], "charge": [1]},
            with_name="Candidate",
            behavior=candidate.behavior,
        )

    # ---- candidate.PtEtaPhiMCandidate ----
    ak.zip(
        {
            "pt": [1.0],
            "eta": [0.5],
            "phi": [0.1],
            "mass": [0.0],
            "charge": [1],
        },
        with_name="PtEtaPhiMCandidate",
        behavior=candidate.behavior,
    )
    # missing charge
    with pytest.raises(ValueError, match="charge"):
        ak.zip(
            {"pt": [1.0], "eta": [0.5], "phi": [0.1], "mass": [0.0]},
            with_name="PtEtaPhiMCandidate",
            behavior=candidate.behavior,
        )
    # charge present, missing mass -> LorentzVector temporal error via super chain
    with pytest.raises(ValueError, match="temporal"):
        ak.zip(
            {"pt": [1.0], "eta": [0.5], "phi": [0.1], "charge": [1]},
            with_name="PtEtaPhiMCandidate",
            behavior=candidate.behavior,
        )

    # ---- candidate.PtEtaPhiECandidate ----
    ak.zip(
        {
            "pt": [1.0],
            "eta": [0.5],
            "phi": [0.1],
            "energy": [4.0],
            "charge": [1],
        },
        with_name="PtEtaPhiECandidate",
        behavior=candidate.behavior,
    )
    with pytest.raises(ValueError, match="charge"):
        ak.zip(
            {"pt": [1.0], "eta": [0.5], "phi": [0.1], "energy": [4.0]},
            with_name="PtEtaPhiECandidate",
            behavior=candidate.behavior,
        )
    with pytest.raises(ValueError, match="temporal"):
        ak.zip(
            {"pt": [1.0], "eta": [0.5], "phi": [0.1], "charge": [1]},
            with_name="PtEtaPhiECandidate",
            behavior=candidate.behavior,
        )

    # duplicate y-component alias
    with pytest.raises(ValueError, match="y-component"):
        ak.zip(
            {"x": [1.0], "y": [2.0], "py": [2.0]},
            with_name="TwoVector",
            behavior=vector.behavior,
        )

    # ---- edm4hep.MomentumCandidate (charge + super-chain to LorentzVector) ----
    from coffea.nanoevents.methods import edm4hep

    ak.zip(
        {
            "px": [1.0],
            "py": [2.0],
            "pz": [3.0],
            "E": [4.0],
            "charge": [1],
        },
        with_name="MomentumCandidate",
        behavior=edm4hep.behavior,
    )
    with pytest.raises(ValueError, match="charge"):
        ak.zip(
            {"px": [1.0], "py": [2.0], "pz": [3.0], "E": [4.0]},
            with_name="MomentumCandidate",
            behavior=edm4hep.behavior,
        )
    # charge present, missing temporal -> LorentzVector super-chain fires
    with pytest.raises(ValueError, match="temporal"):
        ak.zip(
            {"px": [1.0], "py": [2.0], "pz": [3.0], "charge": [1]},
            with_name="MomentumCandidate",
            behavior=edm4hep.behavior,
        )

    # ---- fcc.MomentumCandidate (charge + super-chain to LorentzVector) ----
    from coffea.nanoevents.methods import fcc

    ak.zip(
        {
            "px": [1.0],
            "py": [2.0],
            "pz": [3.0],
            "E": [4.0],
            "charge": [1],
        },
        with_name="MomentumCandidate",
        behavior=fcc.behavior,
    )
    with pytest.raises(ValueError, match="charge"):
        ak.zip(
            {"px": [1.0], "py": [2.0], "pz": [3.0], "E": [4.0]},
            with_name="MomentumCandidate",
            behavior=fcc.behavior,
        )
    with pytest.raises(ValueError, match="longitudinal"):
        ak.zip(
            {"px": [1.0], "py": [2.0], "E": [4.0], "charge": [1]},
            with_name="MomentumCandidate",
            behavior=fcc.behavior,
        )

    # ---- nanoaod.Vertex (x/y/z required) ----
    from coffea.nanoevents.methods import nanoaod

    ak.zip(
        {"x": [1.0], "y": [2.0], "z": [3.0]},
        with_name="Vertex",
        behavior=nanoaod.behavior,
    )
    with pytest.raises(ValueError, match="missing"):
        ak.zip(
            {"x": [1.0], "y": [2.0]},
            with_name="Vertex",
            behavior=nanoaod.behavior,
        )
    with pytest.raises(ValueError, match="missing"):
        ak.zip(
            {"x": [1.0]},
            with_name="Vertex",
            behavior=nanoaod.behavior,
        )

    # ---- nanoaod.SecondaryVertex (pt/eta/phi/mass + super-chain to Vertex) ----
    ak.zip(
        {
            "x": [1.0],
            "y": [2.0],
            "z": [3.0],
            "pt": [1.0],
            "eta": [0.5],
            "phi": [0.1],
            "mass": [0.0],
        },
        with_name="SecondaryVertex",
        behavior=nanoaod.behavior,
    )
    # missing SV-specific field (mass)
    with pytest.raises(ValueError, match="missing"):
        ak.zip(
            {
                "x": [1.0],
                "y": [2.0],
                "z": [3.0],
                "pt": [1.0],
                "eta": [0.5],
                "phi": [0.1],
            },
            with_name="SecondaryVertex",
            behavior=nanoaod.behavior,
        )
    # SV fields present, Vertex x/y/z missing -> super-chain surfaces Vertex error
    with pytest.raises(ValueError, match="missing"):
        ak.zip(
            {
                "pt": [1.0],
                "eta": [0.5],
                "phi": [0.1],
                "mass": [0.0],
            },
            with_name="SecondaryVertex",
            behavior=nanoaod.behavior,
        )


def test_candidate_addition_propagates_charge():
    """Regression test for scikit-hep/coffea#1578.

    ``Candidate + Candidate`` (and any same-class candidate sum) must keep the
    ``charge`` field and sum charges. Before the fix, a module-level
    ``copy_behaviors`` call pre-registered LorentzVector's charge-less ``add``
    for ``(Candidate, Candidate)`` (via ``setdefault`` in ``mixin_class``),
    silently dropping charge.
    """
    from coffea.nanoevents.methods import candidate

    # ---- Candidate + Candidate ----
    c1 = ak.zip(
        {"x": [1.0], "y": [0.0], "z": [0.0], "t": [10.0], "charge": [1]},
        with_name="Candidate",
        behavior=candidate.behavior,
    )
    c2 = ak.zip(
        {"x": [0.0], "y": [1.0], "z": [0.0], "t": [20.0], "charge": [-1]},
        with_name="Candidate",
        behavior=candidate.behavior,
    )
    csum = c1 + c2
    assert "charge" in csum.fields
    assert ak.to_list(csum.charge) == [0]
    assert ak.to_list(csum.x) == [1.0]
    assert ak.to_list(csum.t) == [30.0]

    same_sign = c1 + c1
    assert ak.to_list(same_sign.charge) == [2]

    # ---- PtEtaPhiMCandidate + PtEtaPhiMCandidate ----
    m1 = ak.zip(
        {"pt": [10.0], "eta": [0.5], "phi": [0.1], "mass": [0.105], "charge": [1]},
        with_name="PtEtaPhiMCandidate",
        behavior=candidate.behavior,
    )
    m2 = ak.zip(
        {"pt": [20.0], "eta": [-0.5], "phi": [0.2], "mass": [0.105], "charge": [-1]},
        with_name="PtEtaPhiMCandidate",
        behavior=candidate.behavior,
    )
    msum = m1 + m2
    assert "charge" in msum.fields
    assert ak.to_list(msum.charge) == [0]

    # ---- PtEtaPhiECandidate + PtEtaPhiECandidate ----
    e1 = ak.zip(
        {"pt": [10.0], "eta": [0.5], "phi": [0.1], "energy": [10.6], "charge": [1]},
        with_name="PtEtaPhiECandidate",
        behavior=candidate.behavior,
    )
    e2 = ak.zip(
        {"pt": [20.0], "eta": [-0.5], "phi": [0.2], "energy": [20.6], "charge": [-1]},
        with_name="PtEtaPhiECandidate",
        behavior=candidate.behavior,
    )
    esum = e1 + e2
    assert "charge" in esum.fields
    assert ak.to_list(esum.charge) == [0]


def test_genvistau_addition_propagates_charge():
    """Regression test for scikit-hep/coffea#1578 (GenVisTau asymmetry).

    ``GenVisTau + GenVisTau`` dropped charge while ``GenVisTau + Muon`` kept it,
    because GenVisTau's module-level ``copy_behaviors`` (from
    PtEtaPhiMLorentzVector) ran before its ``@mixin_class`` decorator and
    shadowed the inherited charge-propagating ``Candidate.add``.
    """
    from coffea.nanoevents import NanoAODSchema, NanoEventsFactory

    NanoAODSchema.warn_missing_crossrefs = False
    events = NanoEventsFactory.from_root(
        {"tests/samples/nano_dy.root": "Events"},
        schemaclass=NanoAODSchema,
        mode="eager",
    ).events()

    gvt = events.GenVisTau
    pairs = gvt[ak.num(gvt) >= 2]
    assert len(pairs) > 0, "sample must contain events with >=2 GenVisTau"
    gg = pairs[:, 0] + pairs[:, 1]
    assert "charge" in gg.fields
    assert ak.all(gg.charge == (pairs[:, 0].charge + pairs[:, 1].charge))

    # Cross-class sum must still keep charge (never regressed).
    mu = events.Muon
    common = (ak.num(gvt) >= 1) & (ak.num(mu) >= 1)
    gm = gvt[common][:, 0] + mu[common][:, 0]
    assert "charge" in gm.fields


@pytest.mark.parametrize(
    "name,kin1,kin2",
    [
        (
            "Candidate",
            {"x": 1.0, "y": 2.0, "z": 3.0, "t": 10.0},
            {"x": 0.5, "y": 1.0, "z": 1.5, "t": 4.0},
        ),
        (
            "PtEtaPhiMCandidate",
            {"pt": 10.0, "eta": 0.5, "phi": 0.1, "mass": 1.0},
            {"pt": 5.0, "eta": -0.2, "phi": 1.0, "mass": 0.5},
        ),
        (
            "PtEtaPhiECandidate",
            {"pt": 10.0, "eta": 0.5, "phi": 0.1, "energy": 20.0},
            {"pt": 5.0, "eta": -0.2, "phi": 1.0, "energy": 8.0},
        ),
        ("Muon", None, None),
    ],
)
def test_candidate_subtraction_demotes_to_lorentz_vector(name, kin1, kin2):
    """Candidate subtraction works and yields a plain LorentzVector.

    Differencing charges is only meaningful for a composite candidate, so
    subtraction drops the field rather than guessing.
    """
    from coffea.nanoevents.methods import candidate

    if name == "Muon":
        from coffea.nanoevents import NanoAODSchema, NanoEventsFactory

        NanoAODSchema.warn_missing_crossrefs = False
        events = NanoEventsFactory.from_root(
            {"tests/samples/nano_dy.root": "Events"},
            schemaclass=NanoAODSchema,
            mode="eager",
        ).events()
        mu = events.Muon[ak.num(events.Muon) >= 2]
        assert len(mu) > 0
        a, b = mu[:, 0], mu[:, 1]
    else:
        a = ak.zip(
            {**{k: [v] for k, v in kin1.items()}, "charge": [1]},
            with_name=name,
            behavior=candidate.behavior,
        )
        b = ak.zip(
            {**{k: [v] for k, v in kin2.items()}, "charge": [-1]},
            with_name=name,
            behavior=candidate.behavior,
        )
    diff = a - b
    assert diff.layout.parameter("__record__") == "LorentzVector"
    assert diff.fields == ["x", "y", "z", "t"]
    for c in ("x", "y", "z", "t"):
        assert_allclose(
            ak.to_list(getattr(diff, c)),
            ak.to_list(getattr(a, c) - getattr(b, c)),
            atol=ATOL,
        )


@pytest.mark.parametrize(
    "name,kin,components,cartesian_name",
    [
        ("TwoVector", {"x": [1.0, 2.0], "y": [3.0, -4.0]}, ("x", "y"), "TwoVector"),
        (
            "PolarTwoVector",
            {"rho": [1.0, 2.0], "phi": [0.3, 2.5]},
            ("x", "y"),
            "TwoVector",
        ),
        (
            "ThreeVector",
            {"x": [1.0, 2.0], "y": [3.0, -4.0], "z": [5.0, 6.0]},
            ("x", "y", "z"),
            "ThreeVector",
        ),
        (
            "SphericalThreeVector",
            {"rho": [1.0, 2.0], "theta": [0.4, 2.0], "phi": [0.3, 2.5]},
            ("x", "y", "z"),
            "ThreeVector",
        ),
        (
            "LorentzVector",
            {"x": [1.0, 2.0], "y": [3.0, -4.0], "z": [5.0, 6.0], "t": [10.0, 20.0]},
            ("x", "y", "z", "t"),
            "LorentzVector",
        ),
        (
            "PtEtaPhiMLorentzVector",
            {
                "pt": [1.0, 2.0],
                "eta": [1.2, -0.8],
                "phi": [0.3, 2.5],
                "mass": [3.0, 4.0],
            },
            ("x", "y", "z", "t"),
            "LorentzVector",
        ),
        (
            "PtEtaPhiELorentzVector",
            {
                "pt": [1.0, 2.0],
                "eta": [1.2, -0.8],
                "phi": [0.3, 2.5],
                "energy": [10.0, 20.0],
            },
            ("x", "y", "z", "t"),
            "LorentzVector",
        ),
    ],
)
def test_array_factor_matches_cartesian(name, kin, components, cartesian_name):
    """Scaling by an array of mixed sign agrees with scaling the cartesian vector."""
    a = ak.zip(kin, with_name=name, behavior=vector.behavior)
    cart = ak.zip(
        {c: getattr(a, c) for c in components},
        with_name=cartesian_name,
        behavior=vector.behavior,
    )
    factor = ak.Array([2.0, -3.0])
    one = factor[1:]
    for scaled, ref in (
        (a * factor, cart * factor),
        (a / factor, cart / factor),
        (a[:1] * one, cart[:1] * one),
    ):
        for c in components:
            assert_allclose(
                ak.to_list(getattr(scaled, c)), ak.to_list(getattr(ref, c)), atol=ATOL
            )


def test_ptetaphim_array_factor_dask():
    dask_awkward = pytest.importorskip("dask_awkward")

    a = ak.zip(
        {"pt": [1.0, 2.0], "eta": [1.2, -0.8], "phi": [0.3, 2.5], "mass": [3.0, 4.0]},
        with_name="PtEtaPhiMLorentzVector",
        behavior=vector.behavior,
    )
    factor = ak.Array([2.0, -3.0])
    dak_a = dask_awkward.from_awkward(a, 1)
    dak_factor = dask_awkward.from_awkward(factor, 1)
    for scaled, ref in (
        (dak_a * dak_factor, a * factor),
        (dak_a / dak_factor, a / factor),
    ):
        for c in ("x", "y", "z", "t"):
            assert_allclose(
                ak.to_list(getattr(scaled, c).compute()),
                ak.to_list(getattr(ref, c)),
                atol=ATOL,
            )


@pytest.mark.parametrize(
    "name,temporal",
    [("PtEtaPhiMLorentzVector", "mass"), ("PtEtaPhiELorentzVector", "energy")],
)
def test_polar_lorentz_negative_scalar_matches_cartesian(name, temporal):
    """The time component transforms consistently with the Cartesian components
    under negative scaling."""
    a = ak.zip(
        {"pt": [1.0, 2.0], "eta": [1.2, -0.8], "phi": [0.3, 2.5], temporal: [3.0, 4.0]},
        with_name=name,
        behavior=vector.behavior,
    )
    cart = ak.zip(
        {"x": a.x, "y": a.y, "z": a.z, "t": a.t},
        with_name="LorentzVector",
        behavior=vector.behavior,
    )
    for scaled, ref in ((a * (-2), cart * (-2)), (-a, -cart), (a / (-2), cart / (-2))):
        for c in ("x", "y", "z", "t"):
            assert_allclose(
                ak.to_list(getattr(scaled, c)), ak.to_list(getattr(ref, c)), atol=ATOL
            )


@pytest.mark.parametrize(
    "name,fields,behavior",
    [
        ("TwoVector", ["x", "y"], "vector"),
        ("ThreeVector", ["x", "y", "z"], "vector"),
        ("LorentzVector", ["x", "y", "z", "t"], "vector"),
        ("Candidate", ["x", "y", "z", "t", "charge"], "candidate"),
    ],
)
def test_ak_reducers(name, fields, behavior):
    """Regression test for scikit-hep/coffea#1620"""
    from coffea.nanoevents.methods import candidate

    a = ak.zip(
        {f: [[1.0, 0.0], [], [2.0], [1.0, 2.0]] for f in fields},
        with_name=name,
        behavior={"vector": vector, "candidate": candidate}[behavior].behavior,
    )
    expected_sum = ak.zip(
        {f: [1.0, 0.0, 2.0, 3.0] for f in fields},
        with_name=name,
        behavior={"vector": vector, "candidate": candidate}[behavior].behavior,
    )
    assert_record_arrays_equal(ak.sum(a, axis=1), a.sum(axis=1))
    assert_record_arrays_equal(ak.sum(a, axis=1), expected_sum)
    assert ak.to_list(ak.sum(a, axis=1, mask_identity=True))[1] is None
    assert ak.to_list(ak.count(a, axis=1)) == [2, 0, 1, 2]
    assert ak.to_list(ak.count_nonzero(a, axis=1)) == [1, 0, 1, 2]


_NUMBA_RECORDS = {
    "TwoVector": {"x": [1.0, -2.0, 3.0], "y": [4.0, 5.0, -6.0]},
    "PolarTwoVector": {"rho": [1.0, 2.0, 3.0], "phi": [0.1, -1.2, 2.3]},
    "ThreeVector": {"x": [1.0, -2.0, 3.0], "y": [4.0, 5.0, -6.0], "z": [7.0, 8.0, 9.0]},
    "SphericalThreeVector": {
        "rho": [1.0, 2.0, 3.0],
        "theta": [0.4, 1.1, 2.5],
        "phi": [0.1, -1.2, 2.3],
    },
    "LorentzVector": {
        "x": [1.0, -2.0, 3.0],
        "y": [4.0, 5.0, -6.0],
        "z": [7.0, 8.0, 9.0],
        "t": [20.0, 30.0, 40.0],
    },
    "PtEtaPhiMLorentzVector": {
        "pt": [10.0, 20.0, 30.0],
        "eta": [0.5, -1.5, 2.0],
        "phi": [0.1, -1.2, 2.3],
        "mass": [0.1, 5.0, 10.0],
    },
    "PtEtaPhiELorentzVector": {
        "pt": [10.0, 20.0, 30.0],
        "eta": [0.5, -1.5, 2.0],
        "phi": [0.1, -1.2, 2.3],
        "energy": [20.0, 60.0, 130.0],
    },
}


@numba.njit
def _numba_xy(vectors):
    out = np.empty((len(vectors), 2))
    for i, v in enumerate(vectors):
        out[i, 0] = v.x
        out[i, 1] = v.y
    return out


@numba.njit
def _numba_z(vectors):
    out = np.empty(len(vectors))
    for i, v in enumerate(vectors):
        out[i] = v.z
    return out


@numba.njit
def _numba_mass_of_sum_and_delta_r(a, b):
    out = np.empty((len(a), 2))
    for i in range(len(a)):
        out[i, 0] = (a[i] + b[i]).mass
        out[i, 1] = a[i].deltaR(b[i])
    return out


@pytest.mark.parametrize("name", list(_NUMBA_RECORDS))
def test_vector_records_in_numba(name):
    fields = _NUMBA_RECORDS[name]
    a = ak.zip(fields, with_name=name, behavior=vector.behavior)
    assert_allclose(_numba_xy(a), np.stack([a.x, a.y], axis=1))
    if "LorentzVector" in name or "ThreeVector" in name:
        assert_allclose(_numba_z(a), a.z)
    if "LorentzVector" in name:
        b = a[::-1]
        assert_allclose(
            _numba_mass_of_sum_and_delta_r(a, b),
            np.stack([(a + b).mass, a.delta_r(b)], axis=1),
        )


@numba.njit
def _numba_charges_and_dimuon_mass(muons, p4s):
    charge = 0
    mass = np.full(len(muons), np.nan)
    for i in range(len(muons)):
        for muon in muons[i]:
            charge += muon.charge
        if len(p4s[i]) >= 2:
            mass[i] = (p4s[i][0] + p4s[i][1]).mass
    return charge, mass


def test_nanoaod_collections_in_numba(tests_directory):
    events = NanoEventsFactory.from_root(
        {osp.join(tests_directory, "samples/nano_dy.root"): "Events"},
        schemaclass=NanoAODSchema,
        mode="eager",
    ).events()
    muons = events.Muon
    # collections keep their fields in Numba; naming them as vectors gives vector's math
    p4s = ak.with_name(muons, "PtEtaPhiMLorentzVector")
    charge, mass = _numba_charges_and_dimuon_mass(muons, p4s)
    assert charge == ak.sum(muons.charge)
    two = ak.num(muons) >= 2
    # the muon fields are float32, the mass computed in Numba is float64
    assert_allclose(mass[two], (muons[two][:, 0] + muons[two][:, 1]).mass, rtol=1e-5)
    assert np.isnan(mass[~two]).all()
