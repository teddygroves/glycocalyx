"""Script that runs the enzyme analysis.

We want to statistically test for the effect of enzymes on the glycocalyx thickness and some other parameters.
"""

from pathlib import Path

import arviz as az
import bambi as bmb
import numpy as np
import polars as pl
from matplotlib import pyplot as plt


ROOT = Path(__file__).parent.parent
DATA_FILE = ROOT / "data" / "raw" / "gcx_thickness.csv"
OUT_DIR = ROOT / "data" / "results" / "gcx_thickness"
PLOT_DIR = ROOT / "plots" / "gcx_thickness"
FORMULA_ETA = "log({ycol}) ~ 0 + treatment + (1|mouse)"
FORMULA_SIGMA = "sigma ~ scale(log({ycol}_std))"
YCOLS = ["w", "dx", "s", "lambda", "Ig", "Ie", "Ip", "I0"]
SEED = 1234


# Left panel first, then right. Last field chooses the SP annotation end.
PANELS = (
    (("w", "Δ", "gcx", "right"), ("Ig", "I", "gcx", "right"),
     ("s", "σ", "xy", "left"), ("dx", "Δ", "endo", "left")),
    (("lambda", "λ", "", "left"), ("Ie", "I", "abl", "left"),
     ("Ip", "I", "plsm", "left"), ("I0", "I", "bkg", "right")),
)
CONTRAST = "Saline - Hep/Hyal"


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


def save_effects(effects):
    """Input is Enzyme minus Saline. Reverse only for the two outputs."""
    import csv
    from matplotlib.ticker import FormatStrFormatter

    stats = {}
    rows = []
    for panel in PANELS:
        for key, symbol, sub, side in panel:
            draws = -np.asarray(effects[key], dtype=float)
            if not draws.size or not np.isfinite(draws).all():
                raise ValueError(f"Invalid posterior draws for {key}")
            mean = draws.mean()
            low, high = np.quantile(draws, [0.025, 0.975])
            p = float((draws > 0).mean())
            sp = max(p, 1 - p)
            stats[key] = (mean, low, high, sp)
            label = symbol + ("_" + sub if sub else "")
            rows.append([key, label, CONTRAST, mean, low, high, p, sp])

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "gcx_thickness_effects.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["Test statistic", "Parameter", "Contrast", "Mean",
                         "2.5%", "97.5%", "P(TS > 0)", "SP"])
        writer.writerows(rows)

    with plt.rc_context({
        "font.family": "Arial",
        "font.size": 7,
        "svg.fonttype": "none",
        "axes.grid": False,
        "axes.unicode_minus": False,
    }):
        fig = plt.figure(figsize=(210 / 72, 76 / 72))
        for j, panel in enumerate(PANELS):
            x0, width = [(12, 77), (108, 95)][j]
            ax = fig.add_axes([x0 / 210, 23 / 76, width / 210, 51 / 76])
            # Reserve room for the parameter labels and expand for wider intervals.
            a, b = [(-1.43, 0.88), (-1.43, 1.43)][j]
            low_min = min(stats[item[0]][1] for item in panel)
            high_max = max(stats[item[0]][2] for item in panel)
            b = max(b, high_max + 0.05)
            a = min(a, low_min - (0.28 if j == 0 else 0.15) * (b - low_min))
            step = 0.5 * np.ceil((b - a) / 3.2)
            ax.set_xticks(np.arange(np.ceil((a + 0.05) / step) * step, b - 0.03, step))
            ax.set_xlim(a, b)
            ax.set_ylim(-0.88, 3.84)
            ax.set_yticks([])
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
            ax.tick_params(axis="x", labelsize=7, length=2.4, width=0.8, pad=1)
            for edge in ("top", "left", "right"):
                ax.spines[edge].set_visible(False)
            ax.spines["bottom"].set_linewidth(0.75)
            ax.axvline(0, color="black", lw=0.75, linestyle=(0, (8, 3)), zorder=0)
            ax.set_xlabel(f"Test statistic ({CONTRAST})", fontsize=6.2, labelpad=2)
            ax.xaxis.set_label_coords((52 - x0) / width if j == 0 else 0.5, -0.245)

            for i, (key, symbol, sub, side) in enumerate(panel):
                y = 3 - i
                mean, low, high, sp = stats[key]
                ax.plot([low, high], [y, y], color="black", lw=0.75,
                        solid_capstyle="butt")
                ax.plot(mean, y, "o", ms=3.3, color="black", mec="none")
                # Keep the annotation above the interval and away from zero.
                span = b - a
                x = (min(low, -15 * span / width) if side == "left"
                     else max(high, 15 * span / width))
                ax.annotate(f"{sp:.2f}", (x, y), xytext=(0, 1.9),
                            textcoords="offset points", ha=side, va="bottom",
                            fontsize=5.8)
                offset = -0.5 if j == 0 else -2
                ax.annotate(symbol, (0, y), xycoords=("axes fraction", "data"),
                            xytext=(offset, 1), textcoords="offset points",
                            va="center", fontsize=7)
                if sub:
                    shift = {"Δ": 4.7, "I": 1.9, "σ": 4.3}[symbol]
                    ax.annotate(sub, (0, y), xycoords=("axes fraction", "data"),
                                xytext=(offset + shift, -1.7), textcoords="offset points",
                                va="center", fontsize=4.4)
        fig.savefig(PLOT_DIR / "gcx_thickness_effects.svg", format="svg", facecolor="white")
        plt.close(fig)


def regenerate_effects():
    """Read existing fits only. Never refit or regenerate diagnostics."""
    effects = {}
    for key in YCOLS:
        path = OUT_DIR / f"{key}.nc"
        if not path.is_file():
            raise FileNotFoundError(f"Missing cached fit: {path}")
        treatment = az.from_netcdf(path).posterior["treatment"]
        effects[key] = (treatment.sel(treatment_dim="Enzyme")
                        - treatment.sel(treatment_dim="Saline")).load()
    save_effects(effects)


def plot_ppc_treatment(ax, idata, data, model, ycol):
    chunks = []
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
        chunks.append((subdf, "index", x, qlow, qhigh))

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
    export_ppc(chunks, ycol, f"figS5_profile_model_ppc_{ycol}.csv")

    return ax


def plot_ppc(ax, idata, data, ycol, model):
    # chunks=[]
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
        # chunks.append((subdf, "idata_index", x, qlow, qhigh))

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
    # export_ppc(chunks, ycol, f"ppc_{ycol}.csv")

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
        ts[ycol] = effect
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

    save_effects(ts)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--effects-only", action="store_true",
                        help="Regenerate just the SVG and CSV from cached fits.")
    if parser.parse_args().effects_only:
        regenerate_effects()
    else:
        main()
