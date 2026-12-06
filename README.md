# Sales Demand Forecasting

**Which forecasting method actually works on real sales data?** Five models, from a one-line baseline to machine learning, each forecast a full year ahead and are scored against what really happened. The winner forecasts 2019.

**[Open the interactive results](https://maltigold.github.io/sales-demand-forecasting/)**

![Results page](docs/screenshot.png)

## Results

| Model | Monthly MAPE | MAE | Annual bias |
|---|---|---|---|
| **Holt-Winters** (exponential smoothing) | **20.7%** | **$11.1k** | −12.7% |
| Seasonal naive (same month last year) | 24.9% | $14.0k | −19.8% |
| Gradient boosting (machine learning) | 25.3% | $13.0k | −13.6% |
| Seasonal naive + growth | 27.3% | $14.0k | −8.7% |
| SARIMA | 29.9% | $15.1k | −0.1% |

*Average of two backtests: trained on 2015–2016 to forecast 2017, and on 2015–2017 to forecast 2018.*

* **Holt-Winters cut monthly forecast error by 17%** against the "same month last year" baseline that many businesses use.
* Monthly sales are noisy, but **quarterly totals were forecast to within 12.7%** on average (7.9% for 2018), accurate enough for stock and staffing plans.
* **More complex isn't automatically better.** SARIMA and gradient boosting both lost to Holt-Winters, and gradient boosting barely beat the baseline. With only four years of monthly data, a simple model with the right structure wins.
* **Every model under-forecast** during the 2017–2018 growth spurt, so the 2019 forecast of **$873k (+19%)** is more likely to be too low than too high.
* **September, November and December bring in 43% of annual sales**, so they need planning first.

![Backtest](reports/figures/backtest.png)

![2019 forecast](reports/figures/forecast_2019.png)

![Seasonality](reports/figures/seasonality.png)

## Power BI version

The results are also built in **Power BI Desktop**: [`powerbi/Sales Forecast Dashboard.pbix`](powerbi/Sales%20Forecast%20Dashboard.pbix).

![Power BI dashboard](powerbi/powerbi_screenshot.png)

* Data: `powerbi/sales_forecast_powerbi.csv` (actual and forecast monthly sales) and `powerbi/forecast_models_powerbi.csv` (backtest results).
* DAX measures: `Forecast 2019`, `Actual 2018`, `Forecast Growth = DIVIDE([Forecast 2019], [Actual 2018]) - 1`, `Best Model Error` and `Error Cut vs Baseline`.
* Visuals: KPI cards, actual against forecast sales on one timeline, monthly error by model, and the full model comparison table.

## Method

1. **Data:** daily order lines from the Sample Superstore dataset (already cleaned in my [sales dashboard project](https://github.com/Maltigold/sales-performance-dashboard)), aggregated to 48 months of sales from January 2015 to December 2018.
2. **Rolling-origin backtest:** each model is trained only on the past and forecasts 12 months ahead, twice. This mimics how the forecast would really be used and avoids the optimistic results of a random train/test split.
3. **Models:**
   * *Seasonal naive* and *seasonal naive + growth*: the baselines every model must beat.
   * *Holt-Winters*: damped additive trend and seasonality, fitted on log sales so that seasonal swings grow with the business.
   * *SARIMA (1,0,0)(0,1,1)12* with drift, on log sales.
   * *Gradient boosting*: learns the change from the same month last year using month and time features. Tree models can't extrapolate a trend, so the model predicts the ratio rather than the level.
4. **Metrics:** MAPE (average % error per month), MAE, RMSE and annual bias (is the yearly total too high or too low?).
5. **Final forecast:** the winning model is refitted on all 48 months. An 80% prediction interval comes from 2,000 simulated future paths.

## Run it yourself

```bash
pip install -r requirements.txt
python src/forecast.py     # backtest, 2019 forecast, charts and reports/
python src/build_page.py   # writes the interactive docs/index.html
pytest -q                  # tests
```

## Project structure

```
data/raw/          cleaned order lines
data/processed/    monthly sales series
src/forecast.py    models, backtest, final forecast and charts
src/build_page.py  builds the interactive results page
reports/           forecast and backtest tables, figures
docs/              published results page (GitHub Pages)
tests/             pytest suite
```

## Tools

Python, pandas, statsmodels (Holt-Winters, SARIMA), scikit-learn, Matplotlib, Plotly, pytest

---

Built by [Temitope Abisola](https://maltigold.github.io/Portfolio/) · [LinkedIn](https://www.linkedin.com/in/temitopeabisola)
