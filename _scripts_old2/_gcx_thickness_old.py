"""Script that runs the enzyme analysis.

We want to statistically test for the effect of enzymes on the glycocalyx thickness and some other parameters.
"""

from pathlib import Path

import arviz as az
import bambi as bmb
import numpy as np
import polars as pl
from matplotlib import pyplot as plt

from glycocalyx.plotting import forestplot

ROOT = Path(__file__).parent.parent
DATA_FILE = ROOT / "data" / "raw" / "gcx_thickness.csv"
OUT_DIR = ROOT / "data" / "results" / "gcx_thickness"
PLOT_DIR = ROOT / "plots" / "gcx_thickness"
FORMULA_ETA = "log({ycol}) ~ 0 + treatment + (1|mouse)"
FORMULA_SIGMA = "sigma ~ scale(log({ycol}_std))"
YCOLS = ["w", "dx", "s", "lambda", "Ig", "Ie", "Ip", "I0"]
SEED = 1234


def export_ts(effects, filename):
    """Save one posterior mean and equal-tailed 95% interval per contrast."""
    import csv

    path = ROOT / "data" / "results" / Path(__file__).stem / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, effect in effects.items():
        # Keep chain and draw together, but never pool distinct contrasts.
        extra = [d for d in effect.dims if d not in ("chain", "draw")]
        draws = np.asarray(effect.transpose("chain", "draw", *extra))
        if draws.size != draws.shape[0] * draws.shape[1]:
            raise ValueError(f"Expected a single contrast for {label}: {draws.shape}")
        if not draws.size or not np.isfinite(draws).all():
            raise ValueError(f"Missing or non-finite posterior draws for {label}")
        lower, upper = np.quantile(draws, [0.025, 0.975])
        p_positive = float((draws > 0).mean())
        sp = max(p_positive, 1 - p_positive)
        rows.append([label, draws.mean(), lower, upper, p_positive, sp])
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["Test statistic", "Mean", "2.5%", "97.5%", "P(TS > 0)", "SP"])
        writer.writerows(rows)


def plot_ppc_treatment(ax, idata, data, model, ycol):
    treatment_to_x = {"Saline": 0.4, "Enzyme": 0.6}
    plot_df = data.with_columns(
        x_mean=pl.col("treatment").map_elements(
            treatment_to_x.get, return_dtype=pl.Float64
        ),
        jitter=np.random.normal(loc=0, scale=0.025, size=len(data)),
    ).with_columns(x=pl.col("x_mean") + pl.col("jitter"))
    for (mouse,), subdf in plot_df.with_row_index().group_by("mouse"):
        x = subdf["x"]
        y = subdf[ycol]
        ix = subdf["index"]
        sct = ax.scatter(x, y)
        qlow, qhigh = np.exp(
            idata.posterior_predictive[f"log({ycol})"]
            .quantile([0.025, 0.975], dim=["chain", "draw"])
            .to_numpy()[:, ix]
        )
        lines = ax.vlines(
            x,
            qlow,
            qhigh,
            zorder=-1,
            color="gainsboro",
        )
    ax.set(xlabel="Treatment", ylabel=ycol)
    ax.set_xticks(list(treatment_to_x.values()), list(treatment_to_x.keys()))
    ax.set_xlim(0.3, 0.7)
    ax.legend(
        [sct, lines],
        [
            "Observation (color indicates mouse)",
            "5%-95% posterior predictive interval",
        ],
        frameon=False,
    )
    ax.semilogy()
    return ax


def plot_ppc(ax, idata, data, ycol, model):
    for (mouse,), subdf in (
        data.with_row_index(name="idata_index")
        .sort("mouse")
        .with_row_index(name="index")
        .group_by("mouse")
    ):
        xcol = f"{ycol}_std"
        x = subdf["index"]
        y = subdf[ycol]
        ix = subdf["idata_index"]
        sct = ax.scatter(x, y)
        qlow, qhigh = np.exp(
            idata.posterior_predictive[f"log({ycol})"]
            .quantile([0.025, 0.975], dim=["chain", "draw"])
            .to_numpy()[:, ix]
        )
        lines = ax.vlines(
            x,
            qlow,
            qhigh,
            zorder=-1,
            color="gainsboro",
        )
    ax.semilogy()
    ax.set(xlabel="Arbitrary Order", ylabel=ycol)
    ax.set_xticks([])
    ax.legend(
        [sct, lines],
        [
            "Observation (color indicates mouse)",
            "2.5%-97.5% posterior predictive interval",
        ],
        frameon=False,
    )
    return ax


def main():
    data = pl.read_csv(DATA_FILE)
    ts = {}
    for ycol in YCOLS:
        print(f"\n******\tAnalysing column {ycol}...\t*******")
        idata_file = OUT_DIR / f"{ycol}.nc"
        log_ycol_mean = np.log(data[ycol]).mean()
        priors = {
            "mu": {
                "treatment": bmb.Prior("Normal", mu=log_ycol_mean, sigma=0.5)
            },
            "sigma": {
                # HalfNormal is intentional, this effect must be positive!
                f"scale(log({ycol}_std))": bmb.Prior("HalfNormal", sigma=2)
            },
        }
        formula = bmb.Formula(
            FORMULA_ETA.format(ycol=ycol),
            FORMULA_SIGMA.format(ycol=ycol),
        )
        model = bmb.Model(formula, data.to_pandas(), priors=priors)
        if not idata_file.exists():
            idata = model.fit(target_accept=0.999, seed=SEED)
            model.predict(idata, data=data, kind="response", inplace=True)
            idata.observed_data[f"{ycol}_std"] = data[f"{ycol}_std"]
            idata.to_netcdf(idata_file)
        else:
            idata = az.from_netcdf(idata_file)
        effect = idata.posterior["treatment"].sel(
            treatment_dim="Enzyme"
        ) - idata.posterior["treatment"].sel(treatment_dim="Saline")
        qlow, qhigh = effect.quantile([0.05, 0.95]).to_numpy()
        k = (effect > 0).mean().item()
        sp = max(k, 1 - k)
        name = f"{ycol} (SP = {round(sp, 2)})"
        ts[name] = effect
        f, ax = plt.subplots(figsize=(10, 6))
        ax = plot_ppc(ax, idata, data, ycol, model)
        f.savefig(PLOT_DIR / f"ppc_{ycol}.svg", bbox_inches="tight")
        f, ax = plt.subplots(figsize=(10, 6))
        ax = plot_ppc_treatment(ax, idata, data, model, ycol)
        f.savefig(
            PLOT_DIR / f"ppc_{ycol}_treatment.svg",
            bbox_inches="tight",
        )
        print(az.summary(idata))
        print(f"5% {ycol} effect quantile: {round(qlow, 2)}")
        print(f"95% {ycol} effect quantile: {round(qhigh, 2)}")

    f, ax = plt.subplots(figsize=(10, 6))
    export_ts(ts, "gcx_thickness_effects.csv")
    ax = forestplot(ax, ts, xlabel="Effect difference (Enzyme - Saline)")
    ax.legend(frameon=False)
    f.savefig(PLOT_DIR / "gcx_thickness_effects.svg", bbox_inches="tight")


if __name__ == "__main__":
    main()
