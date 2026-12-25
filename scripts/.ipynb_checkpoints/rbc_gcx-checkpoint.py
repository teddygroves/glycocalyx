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



def export_ppc(chunks, response, filename, quantiles=(0.025, 0.975)):
    """Write the actual scatter and vlines inputs, retaining original row IDs."""
    import csv

    folder = ROOT / "data" / "results" / Path(__file__).stem
    folder.mkdir(parents=True, exist_ok=True)
    ids = ("mouse", "mouse_id", "treatment", "lectin", "vessel_type",
           "vessel", "vessel_id", "capillary_id", "roi", "contour_in_vessel_type",
           "time_rel_min", "size")
    metadata = [key for key in ids if key in chunks[0][0].columns]
    bounds = [f"Predictive {100 * q:g}%" for q in quantiles]
    with (folder / filename).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Observation index", *metadata, "Response", "Plot x",
                         "Observed", *bounds])
        for frame, index, x, low, high in chunks:
            columns = [frame[index], *(frame[key] for key in metadata)]
            columns.extend([[response] * len(frame), x, frame[response], low, high])
            writer.writerows(zip(*(list(col) for col in columns), strict=True))

def treatment_contrast(coef, treatments, *, reverse=False):
    """Identify the fitted comparison for a two-level treatment with intercept."""
    levels = set(treatments.drop_nulls().unique().to_list())
    dims = [d for d in coef.dims if d not in ("chain", "draw")]
    if len(levels) == 2 and len(dims) == 1 and coef.sizes[dims[0]] == 1:
        target = str(coef.coords[dims[0]].item())
        other = {str(x) for x in levels}
        if target not in other:
            raise ValueError(f"Unknown treatment {target!r} in {other}")
        other.remove(target)
        reference = other.pop()
    elif not dims and levels == {0, 1}:
        target, reference = "1", "0"
    else:
        raise ValueError(f"Cannot identify a binary treatment contrast: {levels}, {dims}")
    if reverse:
        target, reference = reference, target
    return f"{target} - {reference}"


def export_ts(effects, filename):
    """Save one posterior mean and equal-tailed 95% interval per contrast."""
    import csv

    path = ROOT / "data" / "results" / Path(__file__).stem / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for (label, parameter, contrast), effect in effects.items():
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
        rows.append([label, parameter, contrast, draws.mean(), lower, upper, p_positive, sp])
    with path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow(["Test statistic", "Parameter", "Contrast", "Mean", "2.5%", "97.5%", "P(TS > 0)", "SP"])
        writer.writerows(rows)
    return rows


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
    chunks=[]
    plot_df = msts.with_row_index("ppc_index").with_columns(qlow=lows, qhigh=highs)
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
            chunks.append((subsubdf, "ppc_index", subsubdf["time_rel_min"],
                           subsubdf["qlow"], subsubdf["qhigh"]))
            ax.vlines(
                subsubdf["time_rel_min"],
                subsubdf["qlow"],
                subsubdf["qhigh"],
                color="gainsboro",
                zorder=-1,
            )
        ax.legend(title="Treatment")
        ax.set(title=f"Mouse {mouse_id}", xlabel="Time relative to treatment")
    export_ppc(chunks, "intensity", "figS13a_rbc_gcx_ppc.csv")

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
    effect = mcmc.posterior["treatment"]
    contrast = treatment_contrast(effect, means["treatment"])
    parameter = "RBC glycocalyx fluorescence intensity (capillary mean)"
    export_ts({("treatment", parameter, contrast): effect}, "rbc_gcx.csv")
    f, _ = bcgcx_forestplot(mcmc)
    f.savefig(PLOT_DIR / "rbc_gcx.svg")


if __name__ == "__main__":
    main()
