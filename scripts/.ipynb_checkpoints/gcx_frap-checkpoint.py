from pathlib import Path

import arviz as az
import bambi as bmb
import numpy as np
import polars as pl
import xarray as xr
from matplotlib import pyplot as plt
from scipy.special import logit

from glycocalyx.util import standardise

ROOT = Path(__file__).parent.parent
RAW_DATA_FILE = ROOT / "data" / "raw" / "gcx_frap" / "gcx_frap.csv"
PREPARED_DATA_FILE = ROOT / "data" / "prepared" / "gcx_frap.csv"
IDATA_DIR = ROOT / "data" / "results" / "gcx_frap"
PLOT_DIR = ROOT / "plots" / "gcx_frap"
TREATMENT_CODES = {"No injection": "N", "Enzyme": "E", "Saline": "S"}
MODEL_FORMULA = "{y} ~ 0 + treatment + (1|mouse) + (1|roi)"
YCOLS = ["alpha", "c0", "cr", "k1", "k2", "r1", "r2", "I_plasma"]
YCOLS_TRANSFORMED = [
    "logit_alpha",
    "log_c0",
    "log_cr",
    "log_k1",
    "log_k2",
    "log_r1",
    "log_r2",
    "log_I_plasma",
]
SEED = 1234


# CSV and figure share the same order, summaries and normalized contrast.
PLOT_ORDER = ("r1", "r2", "k1", "k2", "alpha", "cr", "c0", "I_plasma")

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

            
def save_effects(rows, path):
    """Render a compact, editable SVG. All sizes and offsets are in points."""
    from matplotlib.ticker import FormatStrFormatter

    with plt.rc_context({"svg.fonttype": "none", "font.size": 7,
                         "font.family": "Arial",
                         "axes.unicode_minus": False, "axes.grid": False}):
        fig = plt.figure(figsize=(146 / 72, 126 / 72))
        ax = fig.add_axes([36 / 146, 30 / 126, 102 / 146, 88 / 126])
        # Widen only when necessary to avoid clipping a credible interval.
        left = min(-1, np.floor(min(row[2] for row in rows) * 2) / 2)
        right = max(2, np.ceil(max(row[3] for row in rows) * 2) / 2)
        step = 0.5 * np.ceil((right - left) / 3)
        ax.set_xlim(left, right)
        ax.set_xticks(np.arange(np.ceil(left / step) * step, right + 1e-8, step))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.set_ylim(-0.37, 7.5)
        ax.set_yticks([])
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_linewidth(0.55)
        ax.tick_params(axis="x", labelsize=6.7, length=1.6, width=0.55, pad=1.3,
                       top=False, direction="out")
        ax.set_xlabel("Test statistic\n(Hep/Hyal - Saline)", fontsize=6.4, labelpad=3)
        ax.plot([0, 0], [-0.37, 7], color="black", lw=0.55,
                linestyle=(0, (9, 4)), zorder=0)

        for i, (key, row) in enumerate(zip(PLOT_ORDER, rows, strict=True)):
            _, mean, low, high, _, sp = row
            y = 7 - i
            ax.plot([low, high], [y, y], color="black", lw=0.75, solid_capstyle="butt")
            ax.plot(mean, y, "o", ms=3.5, mec="none", color="black")
            # Keep short-interval annotations above the dot and clear of zero.
            end = high
            if 0 <= high < 0.135 * (right - left):
                end = 0.135 * (right - left)
            ax.annotate(f"{sp:.2f}", (end, y), xytext=(0, 2.1),
                        textcoords="offset points", ha="right", va="bottom",
                        fontsize=5.1, bbox=dict(fc="white", ec="none", pad=0.05))

            # Separate SVG text runs keep subscripts and superscripts editable.
            def label(text, dx, dy=0, size=7):
                ax.annotate(text, (0, y), xycoords=("axes fraction", "data"),
                            xytext=(dx - 18, dy), textcoords="offset points",
                            ha="left", va="center", fontsize=size)

            if key in ("r1", "r2"):
                label("r", -2.4)
                label(key[-1], 0, -2.3, 4.5)
            elif key in ("k1", "k2"):
                label("k", -13.1)
                label("*", -9.7, 2.3, 5)
                label("on" + key[-1], -9.7, -2.5, 4.3)
                label("/I", -1.5)
                label("plsm", 2.5, -2.5, 4.3)
            elif key == "alpha":
                label("α", -2.2)
            elif key in ("cr", "c0"):
                label("I", -4.8)
                label("0", -2.9, -2.5, 4.4)
                label("rec" if key == "cr" else "bsl", -0.5, 2.2, 4.4)
            else:
                label("I", -5.3)
                label("plsm", -3.4, -2.5, 4.3)
        fig.savefig(path, format="svg", facecolor="white")
        plt.close(fig)


PARAMETERS = {
    "r1": "r₁ (component 1 rate)",
    "r2": "r₂ (component 2 rate)",
    "k1": "k_on1*/I_plsm (component 1)",
    "k2": "k_on2*/I_plsm (component 2)",
    "alpha": "α (fraction)",
    "cr": "I0_rec (recovery intensity)",
    "c0": "I0_bsl (baseline intensity)",
    "I_plasma": "I_plsm (plasma intensity)",
}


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


def plot_ppc(ax, idata, data, model, ycol):
    chunks = []
    treatment_to_x = {"S": 0.4, "E": 0.6, "N": 0.8}
    plot_df = data.with_columns(
        x_mean=pl.col("treatment").map_elements(
            treatment_to_x.get, return_dtype=pl.Float64
        ),
        jitter=np.random.normal(loc=0, scale=0.01, size=len(data)),
    ).with_columns(x=pl.col("x_mean") + pl.col("jitter"))
    for (mouse,), subdf in plot_df.with_row_index().group_by("mouse"):
        x = subdf["x"]
        y = subdf[ycol]
        ix = subdf["index"]
        sct = ax.scatter(x, y)
        qlow, qhigh = (
            idata.posterior_predictive[ycol]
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
    ax.set_xlim(0.3, 0.9)
    ax.legend(
        [sct, lines],
        [
            "Observation (color indicates mouse)",
            "2.5%-97.5% posterior predictive interval",
        ],
        frameon=False,
    )
    export_ppc(chunks, ycol, f"ppc_{YCOLS[YCOLS_TRANSFORMED.index(ycol)]}.csv")
    return ax


def prepare_data(raw_data: pl.DataFrame) -> pl.DataFrame:
    return (
        raw_data.with_columns(
            treatment=pl.col("treatment").map_elements(
                TREATMENT_CODES.get, return_dtype=pl.String
            )
        )
        .with_columns(
            mouse=pl.concat_str(
                pl.col("treatment"), pl.col("mouse"), separator="-"
            )
        )
        .with_columns(
            roi=pl.concat_str(pl.col("mouse"), pl.col("roi"), separator="-")
        )
        .filter(pl.col("cr") > 0.0)
        .with_columns(
            logit_alpha=logit(pl.col("alpha")),
            log_c0=np.log(pl.col("c0")),
            log_cr=np.log(pl.col("cr")),
            log_k1=np.log(pl.col("k1")),
            log_k2=np.log(pl.col("k2")),
            log_r1=np.log(pl.col("r1")),
            log_r2=np.log(pl.col("r2")),
            log_I_plasma=np.log(pl.col("I_plasma")),
        )
        .with_columns(
            standardise(pl.col(colname)).alias(colname + "_stnd")
            for colname in YCOLS
        )
    )


def main():
    for directory in (PREPARED_DATA_FILE.parent, IDATA_DIR, PLOT_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    raw_data = pl.read_csv(RAW_DATA_FILE)
    print("preparing data...")
    prepared_data = prepare_data(raw_data)
    prepared_data.write_csv(PREPARED_DATA_FILE)
    print(prepared_data)
    ts = {}
    for ycol, ycol_transformed in zip(YCOLS, YCOLS_TRANSFORMED):
        print(f"Fitting dependent variable {ycol_transformed}...")
        idata_file = IDATA_DIR / f"{ycol}.nc"
        formula = bmb.Formula(MODEL_FORMULA.format(y=ycol_transformed))
        model = bmb.Model(formula, data=prepared_data.to_pandas())
        if not idata_file.exists():
            idata: az.InferenceData = model.fit(target_accept=0.99, seed=SEED)
            model.predict(
                idata,
                data=prepared_data.to_pandas(),
                kind="response",
                inplace=True,
            )
            print(az.summary(idata))
            idata.to_netcdf(str(idata_file))
        else:
            idata = az.from_netcdf(idata_file)
        posterior: xr.Dataset = idata.posterior
        t: xr.DataArray = (
            posterior["treatment"].sel(treatment_dim="E")
            - posterior["treatment"].sel(treatment_dim="S")
        ) / prepared_data[ycol_transformed].mean()
        ts[ycol] = t
        f, ax = plt.subplots(figsize=(10, 6))
        ax = plot_ppc(ax, idata, prepared_data, model, ycol_transformed)
        f.savefig(PLOT_DIR / f"ppc_{ycol}.svg", bbox_inches="tight")
        plt.close(f)
    # Preserve the plotted contrast, including its original normalization.
    table = {
        (key, PARAMETERS[key], "Hep/Hyal - Saline (normalized)"): ts[key]
        for key in PLOT_ORDER
    }
    exported = export_ts(table, "effects.csv")
    rows = [[row[0], *row[3:]] for row in exported]
    save_effects(rows, PLOT_DIR / "effects.svg")


if __name__ == "__main__":
    main()
