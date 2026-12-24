import pytest

from stratarena.stats import wilson


def test_wilson_interval_stays_inside_and_narrows() -> None:
    low, high = wilson(12, 12)
    assert 0.7 < low < 0.8 and high == pytest.approx(1.0)
    assert wilson(0, 12) == pytest.approx((1 - high, 1 - low))
    narrow = wilson(500, 1000)
    assert narrow == pytest.approx((0.469, 0.531), abs=1e-3)
    with pytest.raises(ValueError):
        wilson(0, 0)
