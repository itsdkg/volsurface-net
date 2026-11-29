# volsurface-net

Forecast tomorrow's implied-volatility surface with neural nets and honest baselines, under static no-arbitrage constraints.

> **For research and education. Not investment advice.** This project never connects to a broker and never places or simulates orders. All market data comes from free sources (yfinance) or is synthetic.

![Forecast vs actual on the largest one-day move in the test set](docs/forecast_vs_actual.png)

## Features

- **Synthetic surface generator.** Daily SSVI surfaces driven by a stochastic factor model (short and long ATM variance with jumps, skew, curvature) plus quote noise. Noise-free surfaces are free of calendar and butterfly arbitrage by construction, and a test checks it.
- **Live snapshot collector.** `vs collect SPY` saves one option-chain snapshot per run from yfinance under `data/snapshots/`, picking one expiry near each horizon from 1 week to 18 months. Run it once per trading day to build your own history.
- **Implied-vol inversion and SVI fitting.** Vectorised Black-76 inversion (safeguarded Newton with bisection fallback), put-call-parity forwards, raw SVI per expiry with a butterfly penalty on Gatheral's density g(k), and SSVI fits of whole surfaces.
- **Arbitrage checks.** Discrete calendar (total variance non-decreasing in maturity) and butterfly (call prices convex in strike) checks in numpy for evaluation, and the same checks as a differentiable hinge penalty in PyTorch for training.
- **Six forecasters.** Persistence, PCA-VAR(1), SSVI-parameter AR(1), a CNN on the maturity x strike grid (with and without arbitrage penalty), and an MLP on SSVI parameters that renders its forecast through a differentiable SSVI layer.
- **Evaluation.** RMSE in vol points overall, per cell and per moneyness/maturity bucket, Diebold-Mariano tests against persistence, and arbitrage violation rates of every model's forecasts.
- **Charts** rendered to `docs/`, a CLI (`vs`), 25 offline tests and GitHub Actions CI.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone <this repo> volsurface-net && cd volsurface-net
uv sync                      # installs numpy, scipy, pandas, matplotlib, torch (CPU), yfinance
uv run vs synth              # 2,520 synthetic trading days -> data/synthetic.npz, docs/factors.png
uv run vs train              # fits all six models (about 40 s on a laptop CPU)
uv run vs evaluate           # test-set metrics + charts -> docs/results.md, docs/*.png
uv run pytest -q             # 25 tests, fully offline

# Real data (needs internet; Yahoo data is delayed and unofficial)
uv run vs collect SPY        # one snapshot -> data/snapshots/SPY/<date>.csv.gz
uv run vs fit SPY            # IV inversion + SVI fit of every snapshot -> data/surfaces/SPY.npz
# After 60+ daily snapshots:
uv run vs train --source SPY && uv run vs evaluate --source SPY
```

To collect daily, schedule `uv run vs collect SPY` after the US close (for example with cron at 22:30 UTC on weekdays).

## How it works

```mermaid
flowchart LR
    subgraph Data
        S["vs synth<br/>SSVI + factor SDEs<br/>+ quote noise"]
        C["vs collect SPY<br/>yfinance chain snapshot"] --> F["vs fit<br/>parity forward, IV inversion,<br/>raw SVI per expiry"]
    end
    S --> G["Surface on fixed grid<br/>6 maturities x 11 log-moneyness"]
    F --> G
    G --> B["Baselines<br/>persistence, PCA-VAR,<br/>SSVI-param AR"]
    G --> N["Neural<br/>CNN on grid (+ arb penalty)<br/>MLP on SSVI params"]
    B --> E["vs evaluate<br/>RMSE by bucket, DM test,<br/>calendar + butterfly checks"]
    N --> E
    E --> D["docs/ charts + results"]
```

**Grid.** Every surface lives on log-moneyness k = ln(K/F) in {-0.30, -0.25, ..., 0.20} and maturities {1, 2, 3, 6, 9, 12} months.

**Synthetic dynamics.** Each day is an SSVI surface with ATM total variance theta(T) = L T + (v - L) tau (1 - e^(-T/tau)), so v is short-end variance and L long-end variance; d theta/dT > 0 whenever both are positive, which rules out calendar arbitrage. v follows a CIR process with Poisson jumps (vol spikes), L reverts more slowly with correlated shocks, rho = tanh(r) and log eta follow OU processes, and eta is capped so eta (1 + |rho|) <= 2 (Gatheral and Jacquier's no-butterfly condition). Observed surfaces add Gaussian noise of 0.1 vol points at the money, growing to 0.3 in the wings. All parameters are assumptions chosen to look like index options, not a calibration. Dates in the synthetic set are calendar labels only.

**Real snapshots.** Mid prices come from bid/ask (wide or empty books are dropped; if most of the book is empty the fit falls back to last trades and flags it). The discount factor is exp(-r T) with a flat r (default 4%, `--rate`); the forward is the median of K + (C - P)/D over strikes within 5% of spot, so no dividend assumption is needed. Out-of-the-money options are inverted to implied vols and each expiry gets a weighted raw SVI fit with a penalty on negative g(k) over the quoted range and the model grid. Grid maturities are filled by linear interpolation of total variance in T, which keeps calendar monotonicity.

**Models.** All models forecast surface t+1 from data up to t.

| model | input | output | notes |
|---|---|---|---|
| `persistence` | today | today | random-walk benchmark |
| `pca_var` | today's grid | PCA scores -> VAR(1) | component count (2..8) chosen on validation |
| `ssvi_ar` | today's SSVI fit | AR(1) per parameter | log theta increments, atanh rho, log eta |
| `cnn` | last 5 grids | residual to today | 4 conv layers, zero-initialised head (starts as persistence) |
| `cnn_arb` | last 5 grids | residual to today | same, plus calendar + butterfly hinge penalty in the loss |
| `ssvi_mlp` | last 5 SSVI vectors | SSVI vector -> surface | loss on vols via a differentiable SSVI layer |

Data is split chronologically 70/15/15 (train/validation/test). Neural models use the validation set for early stopping; baselines are fitted on the training set only.

## Results

Run on 2026-11-29, synthetic data from `vs synth` with the default seed (7), 2,520 days, test set = last 378 days. One-day-ahead errors against the observed (noisy) surface, in vol points:

| model | RMSE | MAE | RMSE vs noise-free | DM t vs persistence | days better than persistence | forecasts with any arbitrage |
|---|---|---|---|---|---|---|
| persistence | 1.005 | 0.728 | 0.984 | | | 70.9% |
| pca_var | 0.996 | 0.718 | 0.975 | -1.74 (p=0.08) | 57% | 0.0% |
| **ssvi_ar** | **0.984** | **0.707** | **0.962** | -8.39 (p<0.001) | 73% | 0.0% |
| cnn | 1.002 | 0.725 | 0.981 | -1.36 (p=0.17) | 52% | 71.4% |
| cnn_arb | 0.991 | 0.715 | 0.970 | -2.98 (p=0.003) | 60% | 0.0% |
| ssvi_mlp | 0.985 | 0.709 | 0.964 | -6.97 (p<0.001) | 80% | 0.0% |

Observed test surfaces themselves have at least one discrete butterfly violation 70.6% of the time (1.9% of checks), all caused by the quote noise in the long-dated put wing. Calendar violations: 0 for every model. Seeds 0, 1 and 2 give RMSE 1.002 to 1.004 (`cnn`), 0.989 to 0.991 (`cnn_arb`) and 0.985 to 0.986 (`ssvi_mlp`). Full numbers: [docs/results.md](docs/results.md), [docs/results.json](docs/results.json).

![Error by bucket](docs/error_by_bucket.png)

**What this says, honestly.**

- **Persistence is very hard to beat.** The best model improves RMSE by about 2% (1.005 to 0.984 vol points). Daily surface changes are dominated by unpredictable shocks; with a mean-reversion speed of 5 per year, the predictable part of a one-day move is tiny.
- **The simple SSVI-parameter AR(1) baseline is the best model.** The neural SSVI-MLP essentially ties it (0.985) and beats persistence on more days (80% vs 73%), but does not beat the baseline it is built on.
- **Most of the gain is denoising.** Models that project onto a smooth parametric surface (SSVI fits, PCA) drop the day's quote noise, which persistence carries forward. That is a real effect on real quotes too, but it is not "predicting volatility".
- **The arbitrage penalty helps.** The unconstrained CNN copies the noisy input and reproduces its butterfly violations (71% of forecasts). Adding the penalty removes them entirely and also lowers RMSE (1.002 to 0.991).
- **Errors concentrate where you would expect:** short-dated deep OTM puts (about 1.5 vol points) versus long-dated ATM (about 0.64).
- These numbers are on synthetic data whose dynamics the SSVI baselines match by design (the generator is SSVI). Results on real SPY history may rank models differently.

### Real data so far

One SPY snapshot, collected 2026-11-29 (quotes from the 2026-11-27 session, the half-day after Thanksgiving): 5,237 quotes across 13 expiries from 1 week to 18 months. All 13 SVI slices pass the g(k) >= 0 butterfly check; median SVI fit error 0.29 vol points. One day is not a history, so no real-data forecasting results yet; `vs train --source SPY` refuses to run below 60 days.

![SPY smiles and SVI fits](docs/spy_smiles.png)

| synthetic surface (test day) | SPY surface on the model grid |
|---|---|
| ![synthetic surface](docs/surface_3d.png) | ![SPY surface](docs/spy_surface_3d.png) |

## Project layout

```
src/volsurface_net/
  bs.py         Black-76 prices, vega, vectorised implied-vol inversion
  svi.py        raw SVI and SSVI, fitting
  arbitrage.py  calendar + butterfly checks (numpy) and penalty (torch)
  synth.py      synthetic surface generator
  collect.py    yfinance snapshot collector
  fit.py        snapshot -> IVs -> SVI slices -> grid surface
  models.py     baselines and neural forecasters
  evaluate.py   RMSE by bucket, Diebold-Mariano, violation rates
  plots.py      charts for docs/
  pipeline.py   train / evaluate orchestration
  cli.py        `vs` command
tests/          offline tests (synthetic fixtures only)
```

## Limitations

- **Synthetic results favour SSVI models.** The generator is SSVI, so SSVI-based models have the right functional form by construction.
- **Yahoo data is delayed, unofficial and can be stale** (weekend runs return the last session; bid/ask can be zero outside market hours). SPY options are American; the European Black-76 inversion ignores the early-exercise premium, which is small for OTM options but not zero.
- **Flat discount rate.** Real-data fits use a single flat rate (default 4%) rather than a fitted yield curve.
- **Sticky-moneyness grid.** Forecasts are on a fixed log-moneyness grid; spot moves and the resulting re-centring are not modelled.
- **Short-dated wings are extrapolated.** On real data, grid cells outside the quoted strike range of an expiry (for example 1-month calls at k = 0.15 to 0.20) come from SVI extrapolation.
- **One-day horizon only**, one train/test split, no walk-forward refitting.
- The discrete butterfly check on an 11-point grid can miss violations between grid points.

## Roadmap

- Walk-forward evaluation with periodic refits and multi-day horizons.
- ConvLSTM / attention models over longer histories, and conditioning on underlying returns.
- Rates from FRED and a fitted forward curve; American-exercise correction for ETF options.
- Real-data results once 60+ daily SPY snapshots exist.
- eSSVI (maturity-dependent rho) for both the generator and the parametric models.

## Credits

Built on [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [pandas](https://pandas.pydata.org/), [PyTorch](https://pytorch.org/), [Matplotlib](https://matplotlib.org/) and [yfinance](https://github.com/ranaroussi/yfinance). Method references: J. Gatheral, "A parsimonious arbitrage-free implied volatility parameterization" (SVI, 2004); J. Gatheral and A. Jacquier, "Arbitrage-free SVI volatility surfaces" (SSVI, 2014); F. X. Diebold and R. S. Mariano, "Comparing predictive accuracy" (1995). All code in this repository is original.

## License

MIT. See [LICENSE](LICENSE).
