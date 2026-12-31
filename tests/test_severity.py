import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from severity import delta_v, rank_zones

E, N, W = np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]]), np.array([[-1.0, 0.0]])


def test_angle_changes_delta_v_at_equal_speed():
    assert delta_v([10], E, [10], E)[0] == pytest.approx(0)
    assert delta_v([10], E, [10], N)[0] == pytest.approx(np.sqrt(200) / 2)
    assert delta_v([10], E, [10], W)[0] == pytest.approx(10)


def test_braking_uses_ttc_and_stops_at_zero():
    assert delta_v([10], E, [0], E, ttc=1.0, decel=4)[0] == pytest.approx(3)
    assert delta_v([10], E, [0], E, ttc=2.0, decel=8)[0] == pytest.approx(0)


def test_k_zero_is_ttc_only_and_k_two_favours_speed():
    base = dict(ttc=1.2, hx_a=1.0, hy_a=0.0, hx_b=1.0, hy_b=0.0, v_b=0.0, y=0.0)
    c = pd.DataFrame([{**base, "x": 100.0, "v_a": 3.0}, {**base, "x": 100.0, "v_a": 3.0},
                      {**base, "x": -100.0, "v_a": 20.0}])
    assert rank_zones(c, k=0).index[0] == "East leg, upstream"
    assert rank_zones(c, k=2).index[0] == "West leg, upstream"
