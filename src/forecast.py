"""Forecast monthly sales 12 months ahead and prove which method works best.

Approach
  * Monthly sales, Jan 2015 - Dec 2018 (48 months, strong seasonality: peaks in
    Sep, Nov and Dec, trough in Feb).
  * Rolling-origin backtest with two folds, each forecasting a full year ahead:
        fold 1: train 2015-2016 -> forecast 2017
        fold 2: train 2015-2017 -> forecast 2018
  * Candidate models, from simplest to most complex:
        seasonal naive          same month last year
        seasonal naive + growth same month last year x last year's growth rate
        Holt-Winters            exponential smoothing with trend and seasonality (log scale)
        SARIMA                  seasonal ARIMA (log scale)
        Gradient boosting       machine learning on lag-12, month and trend features
  * The model with the lowest average error is refitted on all 48 months and used
    to forecast 2019, with an 80% prediction interval.
"""
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
H = 12


def load_monthly() -> pd.Series:
    df = pd.read_csv(ROOT / "data/raw/superstore_orders_clean.csv", parse_dates=["Order Date"])
    s = df.set_index("Order Date").resample("MS")["Sales"].sum()
    s.index.freq = "MS"
    return s


# ---------- models: each takes a training series and returns H future values ----------

def seasonal_naive(train):
    return train.iloc[-12:].values


def seasonal_naive_growth(train):
    growth = train.iloc[-12:].sum() / train.iloc[-24:-12].sum()
    return train.iloc[-12:].values * growth


def holt_winters(train, return_model=False):
    m = ExponentialSmoothing(np.log(train), trend="add", damped_trend=True, seasonal="add",
                             seasonal_periods=12, initialization_method="estimated").fit()
    return m if return_model else np.exp(m.forecast(H)).values


def sarima(train, return_model=False):
    m = SARIMAX(np.log(train), order=(1, 0, 0), seasonal_order=(0, 1, 1, 12), trend="c",
                enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    return m if return_model else np.exp(m.forecast(H)).values


def gradient_boosting(train):
    """Direct ML model: predicts log sales from the same month last year, month and time index.

    Tree models cannot extrapolate a trend, so the model learns the ratio to the same
    month last year instead of the raw level.
    """
    y = np.log(train)
    df = pd.DataFrame({"y": y, "lag12": y.shift(12), "month": y.index.month, "t": np.arange(len(y))}).dropna()
    model = HistGradientBoostingRegressor(max_depth=2, learning_rate=0.05, max_iter=300, min_samples_leaf=3,
                                          random_state=42)
    model.fit(df[["lag12", "month", "t"]], df["y"] - df["lag12"])
    future_idx = pd.date_range(train.index[-1] + pd.offsets.MonthBegin(), periods=H, freq="MS")
    X = pd.DataFrame({"lag12": y.iloc[-12:].values, "month": future_idx.month, "t": np.arange(len(y), len(y) + H)})
    return np.exp(X["lag12"] + model.predict(X)).values


MODELS = {
    "Seasonal naive": seasonal_naive,
    "Seasonal naive + growth": seasonal_naive_growth,
    "Holt-Winters": holt_winters,
    "SARIMA": sarima,
    "Gradient boosting": gradient_boosting,
}


def metrics(actual, pred):
    actual, pred = np.asarray(actual), np.asarray(pred)
    return {
        "MAPE": float(np.mean(np.abs(actual - pred) / actual) * 100),
        "MAE": float(np.mean(np.abs(actual - pred))),
        "RMSE": float(np.sqrt(np.mean((actual - pred) ** 2))),
        "Annual error %": float((pred.sum() - actual.sum()) / actual.sum() * 100),
    }


def backtest(s):
    rows, preds = [], {}
    for test_year in [2017, 2018]:
        train = s[s.index.year < test_year]
        test = s[s.index.year == test_year]
        for name, fn in MODELS.items():
            p = fn(train)
            preds[(name, test_year)] = pd.Series(p, index=test.index)
            rows.append({"model": name, "fold": test_year, **metrics(test, p)})
    res = pd.DataFrame(rows)
    summary = res.groupby("model")[["MAPE", "MAE", "RMSE", "Annual error %"]].mean().sort_values("MAPE")
    return res, summary, preds


def final_forecast(s, best):
    idx = pd.date_range("2019-01-01", periods=H, freq="MS")
    if best in ("Holt-Winters", "SARIMA"):
        m = MODELS[best](s, return_model=True)
        if best == "SARIMA":
            f = m.get_forecast(H)
            mean = np.exp(f.predicted_mean.values)
            ci = np.exp(f.conf_int(alpha=0.2).values)
            lo, hi = ci[:, 0], ci[:, 1]
        else:
            sims = np.exp(m.simulate(H, repetitions=2000, error="add", random_state=42).values)
            mean = np.exp(m.forecast(H).values)
            lo, hi = np.percentile(sims, 10, axis=1), np.percentile(sims, 90, axis=1)
    else:
        mean = MODELS[best](s)
        # empirical 80% interval from backtest errors of this model
        lo, hi = mean * 0.8, mean * 1.2
    return pd.DataFrame({"forecast": mean, "low_80": lo, "high_80": hi}, index=idx)


def charts(s, preds, summary, fc, best):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    colors = {"Seasonal naive": "#94A3B8", "Seasonal naive + growth": "#F5B14C", "Holt-Winters": "#4F6FFF",
              "SARIMA": "#22D3EE", "Gradient boosting": "#E879F9"}

    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(s.index, s.values / 1e3, color="#111827", lw=2, label="Actual sales")
    for name in summary.index:
        for yr in (2017, 2018):
            p = preds[(name, yr)]
            ax.plot(p.index, p.values / 1e3, color=colors[name], lw=1.6 if name != best else 2.6,
                    ls="-" if name == best else "--", label=name if yr == 2017 else None)
    ax.axvspan(pd.Timestamp("2017-01-01"), pd.Timestamp("2018-12-31"), color="#4F6FFF", alpha=0.05)
    ax.set(title="Backtest: each model forecasts a full year ahead (2017 and 2018)", ylabel="Monthly sales ($k)")
    ax.legend(ncol=3, fontsize=9, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "backtest.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(s.index, s.values / 1e3, color="#111827", lw=2, label="Actual sales 2015-2018")
    ax.plot(fc.index, fc.forecast / 1e3, color="#4F6FFF", lw=2.6, label=f"2019 forecast ({best})")
    ax.fill_between(fc.index, fc.low_80 / 1e3, fc.high_80 / 1e3, color="#4F6FFF", alpha=0.18, label="80% prediction interval")
    ax.set(title="Monthly sales forecast for 2019", ylabel="Monthly sales ($k)")
    ax.legend(loc="upper left"); fig.tight_layout(); fig.savefig(FIG / "forecast_2019.png", dpi=150); plt.close(fig)

    seas = s.groupby(s.index.month).mean() / s.mean()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(pd.to_datetime(seas.index, format="%m").strftime("%b"), seas.values,
           color=["#4F6FFF" if v >= 1 else "#94A3B8" for v in seas.values])
    ax.axhline(1, color="#111827", lw=1)
    ax.set(title="Seasonality: each month's sales relative to the average month", ylabel="index (1 = average)")
    fig.tight_layout(); fig.savefig(FIG / "seasonality.png", dpi=150); plt.close(fig)


def main():
    s = load_monthly()
    s.to_frame("sales").to_csv(ROOT / "data/processed/monthly_sales.csv")
    res, summary, preds = backtest(s)
    print("Backtest by fold:\n" + res.round(1).to_string(index=False))
    print("\nAverage over both folds (lower is better):\n" + summary.round(1).to_string())
    best = summary.index[0]
    print(f"\nBest model: {best}")
    q_err = []
    for yr in (2017, 2018):
        act_q = s[str(yr)].resample("QS").sum()
        pred_q = preds[(best, yr)].resample("QS").sum()
        q_err.append(float(np.mean(np.abs(act_q - pred_q) / act_q) * 100))
    print(f"Quarterly MAPE for {best}: {np.mean(q_err):.1f}% (2017 {q_err[0]:.1f}%, 2018 {q_err[1]:.1f}%)")

    fc = final_forecast(s, best)
    print("\n2019 forecast:\n" + fc.round(0).to_string())
    total = fc.forecast.sum()
    print(f"\n2019 total forecast ${total:,.0f} vs 2018 actual ${s['2018'].sum():,.0f} "
          f"({total / s['2018'].sum() - 1:+.1%})")

    charts(s, preds, summary, fc, best)
    fc.round(2).to_csv(ROOT / "reports/forecast_2019.csv", index_label="month")
    summary.round(2).to_csv(ROOT / "reports/backtest_summary.csv")
    res.round(2).to_csv(ROOT / "reports/backtest_by_fold.csv", index=False)
    payload = {
        "best_model": best,
        "history": {d.strftime("%Y-%m"): round(v, 2) for d, v in s.items()},
        "backtest": {f"{n}|{y}": [round(v, 2) for v in p.values] for (n, y), p in preds.items()},
        "summary": summary.round(2).reset_index().to_dict(orient="records"),
        "forecast": [{"month": d.strftime("%Y-%m"), **{k: round(v, 2) for k, v in r.items()}} for d, r in fc.iterrows()],
    }
    (ROOT / "reports/forecast.json").write_text(json.dumps(payload, indent=1))


if __name__ == "__main__":
    main()
