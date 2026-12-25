from pathlib import Path

import arviz as az
import bambi as bmb
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from glycocalyx.plotting import forestplot
from glycocalyx.util import get_sign_probability

ROOT = Path(__file__).parent.parent
PLOT_DIR = ROOT / "plots"
RAW_DATA_FILE = ROOT / "data" / "raw" / "rbc_gcx_25_08_2026.csv"
FORMULA_INTENSITY = "intensity ~ 1 + treatment + mouse_id + (1|capillary_id)"
FORMULA_SIGMA = "sigma ~ capillary_id"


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


def hierarchical_prior(sd: float):
    return bmb.Prior(
        "Normal",
        mu=0.0,
        sigma=bmb.Prior("HalfNormal", sigma=sd),
    )


def bcgcx_forestplot(mcmc):
    f, ax = plt.subplots()
    effect = mcmc.posterior["treatment"]
    sp = get_sign_probability(effect)
    ts = {f"treatment_effect (SP: {sp:.2f})": effect}
    export_ts(ts, "rbc_gcx.csv")
    ax = forestplot(ax, ts, xlabel="Treatment effect")
    return f, ax


def plot_result(
    msts: pl.DataFrame,
    mcmc: az.InferenceData,
):
    qs = (0.025, 0.975)
    lows, highs = (
        mcmc.posterior_predictive["intensity"]  # type:ignore
        .quantile(q, dim=["chain", "draw"])
        .to_numpy()
        for q in qs
    )
    plot_df = msts.with_columns(qlow=lows, qhigh=highs)
    f, axes = plt.subplots(1, 3, figsize=[15, 5], sharey=True)
    for ax, ((mouse_id,), subdf) in zip(
        axes,
        plot_df.group_by("mouse_id", maintain_order=True),
    ):
        for (treatment,), subsubdf in subdf.group_by(
            "treatment",
            maintain_order=True,
        ):
            ax.scatter(
                subsubdf["time_rel_min"],
                subsubdf["intensity"],
                label=treatment,
            )
            ax.vlines(
                subsubdf["time_rel_min"],
                subsubdf["qlow"],
                subsubdf["qhigh"],
                color="gainsboro",
                zorder=-1,
            )
        ax.legend(title="Treatment")
        ax.set(title=f"Mouse {mouse_id}", xlabel="Time relative to treatment")
    return f, axes


def main():
    msts = (
        pl.read_csv(RAW_DATA_FILE)
        .with_columns(
            # ct=pl.col("clock_time")
            # .str.to_time("%R:%S.%3f")
            # .cast(pl.Duration("ms")),
            mouse_id=pl.concat_str(pl.lit("M"), pl.col("mouse_id")),
            capillary_id=pl.concat_str(pl.lit("C"), pl.col("vessel_id")),
        )
        .with_columns(
            capillary_id=pl.concat_str(
                pl.col("mouse_id"), pl.col("capillary_id")
            ),
        )
    )
    means = msts.group_by(
        "mouse_id",
        "capillary_id",
        # "blood_cell_id",
        maintain_order=True,
    ).agg(
        pl.col("intensity").mean(),
        pl.col("time_rel_min").min(),
        # pl.col("time").min(),
        pl.col("treatment").first(),
    )
    priors = {
        "Intercept": bmb.Prior("Normal", sigma=30.0),
        "treatment": bmb.Prior("Normal", sigma=30.0),
        "1|capillary_id": hierarchical_prior(sd=10.0),
        "mouse_id": bmb.Prior("Normal", sigma=10.0),
        "sigma_Intercept": bmb.Prior("Normal", sigma=2.0),
        "sigma_capillary_id": bmb.Prior("Normal", sigma=1.0),
    }
    model = bmb.Model(
        formula=bmb.Formula(FORMULA_INTENSITY, FORMULA_SIGMA),
        family="t",
        data=means.to_pandas(),
        priors=priors,
    )
    print(model)
    mcmc = model.fit()
    mcmc = model.predict(mcmc, inplace=False, kind="response")
    f, _ = plot_result(means, mcmc)
    f.savefig(PLOT_DIR / "rbc_gcx_ppc.svg")
    f, _ = bcgcx_forestplot(mcmc)
    f.savefig(PLOT_DIR / "rbc_gcx.svg")


if __name__ == "__main__":
    main()
