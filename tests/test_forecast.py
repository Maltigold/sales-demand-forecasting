import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import forecast  # noqa: E402


def test_monthly_series_is_complete():
    s = forecast.load_monthly()
    assert len(s) == 48
    assert (s > 0).all()


def test_every_model_forecasts_twelve_positive_months():
    s = forecast.load_monthly()
    train = s[s.index.year < 2018]
    for name, fn in forecast.MODELS.items():
        p = fn(train)
        assert len(p) == 12, name
        assert np.all(np.isfinite(p)) and np.all(p > 0), name


def test_metrics():
    m = forecast.metrics([100, 200], [110, 180])
    assert round(m["MAPE"], 1) == 10.0
    assert m["MAE"] == 15
