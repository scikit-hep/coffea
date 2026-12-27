import numpy as np
import pytest

from coffea.lookup_tools.dense_mapped_lookup import dense_mapped_lookup


def test_missing_bin_does_not_use_last_formula():
    lookup = dense_mapped_lookup(
        axes=(np.array([0.0, 1.0, 2.0]),),
        mapping=np.array([0, -1]),
        formulas=np.array(["2.0", "9.5"]),
        feval_dim=0,
    )
    values = np.array([0.5, 1.5])
    with pytest.raises(ValueError, match="No correction was available"):
        lookup(values)
    np.testing.assert_array_equal(lookup(values, ignore_missing=True), [2.0, 1.0])
