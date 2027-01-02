# Project Sigma FX · USD/KRW factor attribution

Project Sigma FX studies how much of each day's USD/KRW move can be explained by changes in currencies, rates, equities and foreign investor flows. It includes data preparation, rolling regressions, residual tests and an offline dashboard.

[Setup](#setup) · [Run the study](#run-the-study) · [Factor selection](#factor-selection) · [데이터 준비](research/fx/README.md) · [6팩터 분석](docs/krw_factors.md) · [연도별 조합 검증](docs/krw_search.md) · [10년 칼만 필터 검증](docs/krw_kalman.md)

**Scope.** The model estimates exposures from earlier observations, then uses today's market moves to explain today's USD/KRW return. Walk-forward validation tests how well those exposures carry over. A tradable forecast would need a decision time, inputs available by that time and a return measured afterwards.

## Forecast validation · USD/KRW

**Current decision.** Use the prior-close Fed funds futures estimate as the policy benchmark. In [Phase 10 · consensus and event timing](docs/forecast/phase10.md), the implied move correlated 0.993 with the target-rate change across 39 quarterly meetings and 0.108 with the one-day USD/KRW return. Correcting it with the survey residual increased walk-forward rate MAE from 1.80 to 2.05 bp. The next comparison returns to the daily forecast models, with separate tests for return and variance. No daily factor has been added.

[Phase 9 · event universe and measurement](docs/forecast/phase9.md) records release times, revision flags and paired documents. [Phase 8 · Astra replay](docs/forecast/phase8.md) scored 525 responses over 105 meetings. Across 57 post-statement windows, direct high-effort RMSE was 66.93 bp versus 67.15 bp for no change. The difference was inconclusive. [The input audit](docs/forecast/phase8_pit.md) traces 6,316 source uses.

In a [separate forecast study](docs/krw_fomc_forecast.md), the 252-observation rolling model had an RMSE of 54.96 bp over 1,747 forecasts in 2019–25. Predicting no change gave 54.24 bp. The pilot delays weekly FX inputs and outcome labels, uses current data vintages and measures returns starting at the first New York noon on a later quote date after each statement. The FOMC keyword control also failed to beat no change. Across 57 post-statement windows, adding both inflation and labor signals from any of three OpenAI models increased squared error relative to a rate-decision control.

The [six-stage study in Korean](docs/forecast/final.md) tests signed returns, directional probabilities and variance separately. In a 231-observation 2026 check ending December 4, no active return forecast beat no change. A 50/50 blend of EWMA and a log-link variance regression reduced mean QLIKE from 9.4380 to 9.4253. Its uncertainty interval included zero. No candidate passed the full adoption rule.

[Protocol](docs/forecast/protocol.md) · [All daily comparisons](docs/forecast/results.md) · [Offline reproduction](docs/forecast/reproduce.md)

The [forecast error review](docs/krw_error_review.md) separates signed returns, direction and variance. It compares the ten largest misses with the five largest losses relative to no change, and distinguishes FOMC announcements during each return interval from forecasts made after publication.

## Ten years of same-day attribution

On **2,203 common dates in 2016–25**, the continuous Kalman filter explained **49.40%** of daily return variation, compared with **48.79%** for rolling OLS. The improvement reversed in 2021–25. We retain the six-factor, 126-observation OLS model as the reference.

| Six-factor model | 10-year RMSE (bp) | 10-year R² | 2021–25 R² | 2023 R² |
| --- | ---: | ---: | ---: | ---: |
| Rolling OLS, 126 observations | 39.55 | 48.79% | 42.95% | 33.53% |
| Kalman filter restarted every window | 39.49 | 48.96% | 43.04% | 33.84% |
| Continuous Kalman filter | 39.32 | 49.40% | 42.73% | 37.39% |

The [continuous filter](factor_pipeline/krw_kalman.py) carries the previous state and its covariance forward. It scores each day's return before updating the state with that return. The paired 95% block-bootstrap interval for the RMSE difference versus OLS was −0.76 to +0.27 bp.

**Why was 2023 difficult?** The Asia basket added just 0.26 percentage points of R² in the second quarter. Adding the preceding H.10 observation's dollar return alongside the current basket raised 2023 OLS R² from 33.53% to 40.44%, but reduced it in 2024 and 2025. This was an exploratory test motivated by the 2023 errors. The [ten-year study and replication steps](docs/krw_kalman.md) cover the quarterly results, annual tuning and the separate CNH series used for the extended subset search.

## FX research

**How much of a move in USD/KRW can other markets explain?** On 3 December 2024, USD/KRW rose by ₩21.70 per dollar. The six-factor model implied a fall of ₩2.88. The difference, **+₩24.58 per dollar**, was 5.55 standard deviations above the recent mean residual. A positive residual means the won was weaker than the model implied.

The [rolling regression](factor_pipeline/krw.py) fits an intercept and slopes by ordinary least squares (OLS) using QR factorization on the **previous 126 matched observations**. It then applies those coefficients to the current factor readings. The target is the simple return between New York noon quotes, in basis points (bp). The residual is the observed return minus the fitted return.

### Does the timing of Korean equity flows matter?

All four specifications use the same training windows and **1,136 evaluation dates** from 5 January 2021 to 30 December 2025.

- **Two currency factors.** The dollar basket averages EUR, GBP, CAD and CHF returns quoted in local currency per dollar. The Asia factor starts with the average of CNY, TWD and SGD returns, then removes the dollar exposure estimated over the training window. Both exclude KRW.
- **Three additional factors.** The five-factor model adds the log change in VIX, the change in the three-year yield spread (US minus Korea) and a US semiconductor basket's excess return over the US market. All three use earlier closes. The study selected the semiconductor stocks retrospectively.
- **Korean equity flow.** The sixth factor measures foreign net purchases of KOSPI equities. The two versions use flows through the prior Seoul session or through the same calendar day in Seoul.

| Rolling OLS specification | RMSE (bp) | MAE (bp) | 2025 RMSE (bp) |
| --- | ---: | ---: | ---: |
| Dollar and Asia baskets | 45.60 | 34.27 | 39.69 |
| Five factors | 43.67 | 33.23 | **39.53** |
| Five factors + prior Seoul flow | 43.98 | 33.46 | 40.10 |
| Five factors + same-day Seoul flow | **42.73** | **32.50** | 39.92 |

Same-day flow reduced full-sample RMSE by **0.94 bp** relative to five factors, but increased it by **0.38 bp** in 2025. Across all 1,136 dates the same-day model explained 42.7% of the variation in USD/KRW returns (R²). Differences use unrounded errors.

**Interpretation.** The currency baskets use same-day moves, the Fed releases H.10 quotes weekly, and the study uses current data vintages. The results measure how much of the observed move the factors explain. Forecasting tomorrow’s return would require a separate test.

## Factor selection

The two five-year experiments below use the same **1,092 dates in 2021–25**. Requiring all five additional inputs removed 44 dates from the original study. We refit every model on this common calendar, including the six-factor reference. Its 126-observation RMSE therefore changes from 42.73 to 42.96 bp.

### Did any of five more daily factors improve the model?

The [first experiment](docs/krw_subsets.md) kept the six factors and tested all 32 combinations of offshore yuan returns, US two-year yield changes, Brent returns, momentum and a carry proxy. We used 875 dates in 2021–24 to choose a subset and 217 dates in 2025 to evaluate it. The rolling window stayed at 126 observations.

Adding USD/CNH alone minimized selection RMSE (43.27 vs 43.65 bp). In 2025, RMSE rose from 40.06 to 40.20 bp. The paired 95% interval for the change was −0.46 to +0.95 bp. We retain the six-factor reference. This compares historical attribution using same-date market readings. Earlier exploratory work already examined 2025.

### Does selecting the factors again each year help?

The [walk-forward experiment](docs/krw_search.md) allowed any of the 11 factors to enter or leave. We evaluated **2,048 subsets × 3 windows**, including an intercept-only model. Each January we chose the subset with the lowest pooled RMSE through the prior December, starting with 176 daily errors in 2020. The chosen factors stayed fixed for one year while their coefficients updated daily.

| Window (observations) | Fixed six RMSE (bp) | Annual selection RMSE (bp) | All 11 RMSE (bp) | Fixed six R² | Annual selection R² |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 63 | 44.53 | 45.32 | 46.68 | 38.71% | 36.52% |
| 126 | **42.96** | 43.41 | 43.73 | **42.95%** | 41.75% |
| 252 | 43.31 | 43.78 | 43.60 | 42.02% | 40.76% |

Choosing the window and subset together each January produced **43.72 bp RMSE and 40.92% R²**. This rule beat the 126-observation reference in three years, but larger errors in 2022 and 2024 outweighed those gains. Only five annual decisions are available.

**What did hindsight reveal?** Replacing semiconductors with USD/CNH at 126 observations gave the lowest five-year RMSE (42.63 bp, R² 43.82%). We identified that combination using all five years. The Asia basket appeared in every one of the 15 annual winners across the three windows. The [year-by-year results](docs/krw_search.md) separate these retrospective rankings from the choices made with earlier data.

## USD/KRW residual distribution

For the six-factor model with same-day flow, each z-score measures how far the current error falls from the mean of the previous 60 errors, in units of their sample standard deviation.

```python
history = errors.shift(1).rolling(60)
z = (errors - history.mean()) / history.std(ddof=1)
```

![USD/KRW residual histogram and simulated tail counts. There were 12 days with an absolute z-score of at least 3, versus 4.84 on average under Gaussian errors.](docs/krw_residuals.svg)

**Twelve days accounted for 11.1% of total squared error.** The model flagged 60 days for review at `|z| ≥ 2`. Of those, 12 reached `|z| ≥ 3`, just 1.06% of the full sample. Scores ranged from −5.95 to +5.55.

The [distribution test](scripts/krw_robust.py) repeats the same rolling standardization on 5,000 series of independent Gaussian errors. This accounts for the extra variation from estimating the mean and scale over short, overlapping windows.

- **Center.** For `|z| < 3`, the largest gap between the empirical and truncated normal cumulative distributions on the test grid was 0.0248 (Monte Carlo p = 0.093).
- **Tails.** The simulations averaged **4.84** days with `|z| ≥ 3`. Only 6 of 5,000 reached 12 or more (one-sided Monte Carlo p = 0.0014 with the plus-one correction).

**Did a heavier-tailed model help?** Student-t regression downweights extreme errors during fitting. With 10 degrees of freedom it yielded **42.71 bp** RMSE versus **42.73 bp** for OLS. The 95% paired block bootstrap interval for the difference spanned zero (−0.21 to +0.15 bp). The sample shows more extremes than this Gaussian benchmark predicts, with no clear improvement in RMSE from the Student-t fit.

## Setup

Use Python 3.11 or later. Run these commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

The tests run offline after installation. For Excel imports, install `openpyxl` for XLSX or `xlrd` for XLS. CSV imports use the base requirements.

## Run the study

The [input guide](research/fx/README.md) covers file formats, calendars and sources. Keep market inputs under `data/fx/` and generated files under `reports/krw/`. Both directories stay local.

1. Fetch a fresh H.10 and FRED snapshot, or use a local one containing `h10.csv` and `us.csv`.
2. For the six-factor study, add Korean three-year yields under `imports/ecos/` and KOSPI foreign flows under `imports/krx/` inside `data/fx/`. Build `derived/crsp/us_chips.csv` from licensed, normalized CRSP data, or reuse a local copy. The [basket builder](research/fx/crsp_semis.py) takes a data root containing `normalized/crsp/`.
3. Build the panel and fit the models. Use a new output directory each time. The basic run can use the public series alone. The matched comparison, robustness checks, reversal tests and dashboard require all six factors.

```bash
# Skip the download if the snapshot is already available.
snapshot=new-snapshot
python research/fx/fetch_fred.py --out "data/fx/raw/$snapshot"

# For a full build, prepare the Korean inputs and CRSP basket before this step.
panel=data/fx/derived/krw-replay
reports=reports/krw/replay
python research/fx/prepare.py --snapshot "$snapshot" --out "$panel"
python scripts/run_krw.py --panel "$panel" --out "$reports/main-release"
```

### Six-factor analysis and dashboard

Continue in the same shell after confirming that `main-release/matched_six_seoul.csv` exists.

```bash
python scripts/krw_robust.py --panel "$panel" \
  --reference "$reports/main-release/matched_six_seoul.csv" --out "$reports/robust"
python scripts/krw_reversal.py --panel "$panel" \
  --folder "$reports/robust" --out "$reports/reversal"
for n in 63 252
do
  python scripts/run_krw.py --window "$n" --panel "$panel" \
    --out "$reports/w$n-release" --no-bootstrap
done
python scripts/build_krw_desk.py --root "$reports" --panel "$panel" \
  --out "$reports/KRW_Factor_Desk.html"
```

Open `KRW_Factor_Desk.html` locally to inspect daily contributions, residual flags, sensitivity to window length and a hypothetical NDF hedge. The generated page embeds daily observations.

- [`run_krw.py`](scripts/run_krw.py) writes `matched.csv` for the table and `matched_six_seoul.csv` for daily contributions and residuals.
- [`krw_robust.py`](scripts/krw_robust.py) writes `normality.json`, `errors.csv` and `metrics.csv` and compares OLS, Student-t and Kalman estimates.
- [`krw_reversal.py`](scripts/krw_reversal.py) checks consecutive observations and delayed entry. For 48 observations with `2 ≤ |z| < 3`, spot moved against the residual by an average of 30.49 bp by the next quote and 2.17 bp over the following interval. The first interval starts at the same quote used to calculate the signal.

### Reproduce the subset experiments

Use the six-factor panel from the steps above. Prepare a separate [daily input CSV](docs/krw_subsets.md#일별-입력) with columns `date,usd_cnh,dgs2,brent,fed_mid,bok_base`. The [annual search](docs/krw_search.md#재현-방법) needs 2019 market data and the policy rates in effect at the end of 2018 to initialize the longest window. The tests use synthetic inputs and run without these files.

```bash
python scripts/krw_subsets.py --panel "$panel" \
  --external data/fx/imports/subsets-2020-25/daily.csv \
  --out "$reports/subsets-32"
python scripts/krw_search.py --panel "$panel" \
  --external data/fx/imports/subsets-2019-25/daily.csv \
  --out "$reports/search-11"
```

In `search-11/`, read `walk_forward.csv` for the annual choices and their performance, `subsets.csv` for retrospective rankings and `effects.csv` for standalone R², Shapley contributions and the effect of removing each factor. Each run also records the daily errors and an input manifest. Use a fresh output directory for each run.

## Code origins

The [model and dashboard](https://github.com/Park-chul1/Project-Sigma/tree/0c71660a77c0890817000ef0261593c3566d2362) and [input pipeline](https://github.com/Park-chul1/sigma-data/tree/f9a3a6120d48c10213065169fab6fbfd621685b3/research/fx) come from the two linked revisions. This repository includes the QR solver, factor scoring, CRSP quality rules and calendar helpers needed for FX. Neither source repository needs to be installed.
