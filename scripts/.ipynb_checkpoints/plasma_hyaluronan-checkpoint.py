from pathlib import Path

import arviz as az
import bambi as bmb
import polars as pl
from matplotlib import pyplot as plt
import numpy as np

from glycocalyx.plotting import forestplot

ROOT = Path(__file__).parent.parent
RAW_DATA_FILE = ROOT / "data" / "raw" / "plasma_hyaluronan.csv"
PREPARED_DATA_FILE = ROOT / "data" / "prepared" / "plasma_hyaluronan.csv"
IDATA_DIR = ROOT / "data" / "results" / "plasma_hyaluronan"
PLOT_DIR = ROOT / "plots" / "plasma_hyaluronan"
FORMULA_MU = "log(concentration) ~ treatment + (1|mouse)"
FORMULA_SIGMA = "sigma ~ treatment"
SEED = 1234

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


def plot_ppc(ax, idata, data, model):
    chunks = []
    treatment_to_x = {"Saline": 0.4, "Enzymes": 0.6}
    plot_df = data.with_columns(
        x_mean=pl.col("treatment").map_elements(
            treatment_to_x.get, return_dtype=pl.Float64
        ),
        jitter=np.random.normal(loc=0, scale=0.01, size=len(data)),
    ).with_columns(x=pl.col("x_mean") + pl.col("jitter"))
    for (mouse,), subdf in plot_df.with_row_index().group_by("mouse"):
        x = subdf["x"]
        y = subdf["concentration"]
        ix = subdf["index"]
        sct = ax.scatter(x, y)
        qlow, qhigh = np.exp(
            idata.posterior_predictive["log(concentration)"]
            .quantile([0.025, 0.975], dim=["chain", "draw"])
            .to_numpy()[:, ix]
        )
        chunks.append((subdf, "index", x, qlow, qhigh))
        lines = ax.vlines(
            x,
            qlow,
            qhigh,
            zorder=-1,
            color="gainsboro",
        )
    ax.semilogy()
    ax.set(xlabel="Treatment", ylabel="Concentration")
    ax.set_xticks(list(treatment_to_x.values()), list(treatment_to_x.keys()))
    ax.set_xlim(0.3, 0.7)
    ax.legend(
        [sct, lines],
        [
            "Observation (color indicates mouse)",
            "2.5%-97.5% posterior predictive interval",
        ],
        frameon=False,
    )
    export_ppc(chunks, "concentration", "ppc.csv")

    return ax


def main():
    data = pl.read_csv(RAW_DATA_FILE)
    ts = {}
    formula = bmb.Formula(FORMULA_MU, FORMULA_SIGMA)
    priors = {
        # Unlikely that any mouse is more than 0.6 different from
        # the others on log scale
        "1|mouse": bmb.Prior(
            "Normal",
            mu=0.0,
            sigma=bmb.Prior("HalfNormal", sigma=0.3),
        )
    }
    model = bmb.Model(formula, data=data.to_pandas(), priors=priors)
    idata_file = IDATA_DIR / "idata.nc"
    if not idata_file.exists():
        idata: az.InferenceData = model.fit(target_accept=0.99, seed=SEED)
        model.predict(idata, data=data, kind="response", inplace=True)
        print(az.summary(idata))
        idata.to_netcdf(str(IDATA_DIR / "idata.nc"))
    else:
        idata = az.from_netcdf(idata_file)
    t = -idata.posterior["treatment"]
    k = (t > 0).mean().to_numpy().item()
    sp = max(k, 1 - k)
    ts[f"Enzyme effect (SP={round(sp, 2)})"] = t
    f, ax = plt.subplots(figsize=(10, 6))
    # The plotted statistic is the negative of the fitted coefficient.
    contrast = treatment_contrast(idata.posterior["treatment"], data["treatment"], reverse=True)
    parameter = "Plasma hyaluronan concentration (natural log)"
    export_ts({("treatment", parameter, contrast): t}, "effects.csv")
    ax = forestplot(ax, ts, xlabel="Enzyme effect")
    ax.legend(frameon=False)
    f.savefig(PLOT_DIR / "effects.svg", bbox_inches="tight")
    f, ax = plt.subplots(figsize=(10, 6))
    ax = plot_ppc(ax, idata, data, model)
    f.savefig(PLOT_DIR / "ppc.svg", bbox_inches="tight")


if __name__ == "__main__":
    main()
