import pandas as pd
import pytest

from experiment import DAY, conversions, estimate, sample_size, simulate


def test_window_and_repeats():
    a = pd.DataFrame(
        {"user_id": [1, 2, 3], "variant": list("ABA"), "assigned_at": [1, 1, 1]}
    )
    b = pd.DataFrame({"user_id": [1, 1, 2, 2], "booked_at": [1, 2, 0, 1 + 7 * DAY]})
    assert conversions(a, b, 8 * DAY).converted.tolist() == [1, 0, 0]


def test_double_assignment():
    a, b = simulate(100)
    with pytest.raises(ValueError, match="one assignment"):
        conversions(pd.concat([a, a]), b, 21 * DAY)


def test_incomplete():
    with pytest.raises(ValueError, match="follow-up"):
        conversions(*simulate(), 14 * DAY)


def test_imbalance():
    with pytest.raises(ValueError, match="Traffic"):
        estimate(
            pd.DataFrame(
                {"variant": ["A"] * 300 + ["B"] * 100, "converted": [0, 1] * 200}
            )
        )


def test_null():
    _, r = estimate(
        pd.DataFrame({"variant": ["A"] * 100 + ["B"] * 100, "converted": [0, 1] * 100})
    )
    assert r["p_value"] == 1 and r["low"] < 0 < r["high"]


def test_power():
    assert 14000 < sample_size() < 15000
    assert sample_size(delta=0.005) > 3 * sample_size()
