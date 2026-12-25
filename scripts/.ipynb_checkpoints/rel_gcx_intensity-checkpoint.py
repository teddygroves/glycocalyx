from pathlib import Path

import arviz as az
import cmdstanpy
import numpy as np
import polars as pl
from matplotlib import pyplot as plt

from glycocalyx.plotting import forestplot
from glycocalyx.util import get_ln_mean, standardise

ROOT = Path(__file__).parent.parent
RAW_DATA_FILE = ROOT / "data" / "raw" / "rel_gcx_intensity.csv"
PIXEL_FILE = ROOT / "data" / "prepared" / "rel_gcx_intensity_pixels.csv"
CONTOUR_FILE = ROOT / "data" / "prepared" / "rel_gcx_intensity_contours.csv"
STAN_FILE = ROOT / "src" / "glycocalyx" / "model.stan"
IDATA_FILE = ROOT / "data" / "results" / "rel_gcx_intensity" / "idata.nc"
PLOT_DIR = ROOT / "plots" / "rel_gcx_intensity"
GROUP_COLS = ["lectin", "mouse", "vessel_type", "contour_in_vessel_type"]
SEED = 1234


VESSEL_NAMES = {
    "pa": "pial arteriole", "pea": "penetrating arteriole",
    "bp_a": "arteriolar branch point", "bp_v": "venular branch point",
    "pv": "pial venule", "av": "ascending venule", "c": "capillary",
    "cap": "capillary",
}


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


def jsonize(d: dict):
    def jsonize_value(val):
        if isinstance(val, int):
            return val
        elif isinstance(val, float):
            return val
        elif isinstance(val, pl.Series):
            return val.to_numpy()
        else:
            msg = f"Can't jsonize {val}"
            raise ValueError(msg)

    return {k: jsonize_value(v) for k, v in d.items()}


VesselType = pl.Enum(["pa", "pea", "bp_a", "bp_v", "pv", "av"])
LectinVesselType = pl.Enum(
    [
        "lea:pa",
        "wga:pa",
        "lea:pea",
        "wga:pea",
        "lea:bp_a",
        "wga:bp_a",
        "lea:bp_v",
        "wga:bp_v",
        "lea:pv",
        "wga:pv",
        "lea:av",
        "wga:av",
    ]
)


def resid_scatter(msts, idata, qlow=0.025, qhigh=0.975, colorcol="lectin"):
    dim = ["chain", "draw"]
    points = msts.with_row_index(name="idata_index").sort(colorcol)
    points = points.with_row_index(name="index").with_columns(
        qlow=idata.posterior_predictive["yrep"]
        .quantile(qlow, dim=dim)
        .values[points["idata_index"]],
        qhigh=idata.posterior_predictive["yrep"]
        .quantile(qhigh, dim=dim)
        .values[points["idata_index"]],
        x=pl.col("index") / len(points),
    )
    export_ppc(
        [(points, "idata_index", points["x"], points["qlow"], points["qhigh"])],
        "ln_y_norm_mean_std", f"resid_scatter_{colorcol}.csv", (qlow, qhigh),
    )
    f, ax = plt.subplots()
    for (groupname,), subdf in points.group_by(colorcol):
        ax.scatter(
            subdf["x"],
            subdf["ln_y_norm_mean_std"],
            label=f"{colorcol.replace('_', ' ').capitalize()}: {groupname}",
            alpha=0.8,
        )
    ax.vlines(
        points["x"],
        points["qlow"],
        points["qhigh"],
        zorder=-1,
        label=f"{100 * qlow:g}%-{100 * qhigh:g}% posterior predictive interval",
        color="gainsboro",
    )
    ax.set(
        xlabel="Arbitrary order",
        ylabel="Igcx relative to PA (ln scale, standardised)",
        xticks=[],
    )
    ax.legend(frameon=False, loc=(1.0, 0.5))
    return f, ax


def prepare_data():
    pxl_raw = pl.read_csv(RAW_DATA_FILE, infer_schema_length=50000)
    pixel = (
        pxl_raw.with_columns(ln_y=np.log(pl.col("I_gcx")))
        .pipe(lambda df: df.with_columns(mouse_vt_ln_mean=get_ln_mean(df)))
        .with_columns(ln_y_norm=pl.col("ln_y") - pl.col("mouse_vt_ln_mean"))
    )
    contour_group = pixel.group_by(GROUP_COLS)
    contour = (
        contour_group.agg(pl.col("ln_y_norm").mean().alias("ln_y_norm_mean"))
        .with_columns(ln_y_norm_mean_std=standardise(pl.col("ln_y_norm_mean")))
        .with_columns(size=contour_group.len()["len"])
        .sort(*GROUP_COLS)
    )
    contour.write_csv(CONTOUR_FILE)
    pixel.write_csv(PIXEL_FILE)


def fit():
    msts = (
        pl.read_csv(CONTOUR_FILE)
        .with_columns(
            lectin=pl.col("lectin").cast(pl.Categorical),
            mouse=pl.col("mouse").cast(pl.Categorical),
            vessel_type=pl.col("vessel_type").cast(VesselType),
            lectin_vessel_type=pl.concat_str(
                [pl.col("lectin"), pl.col("vessel_type")], separator=":"
            ).cast(LectinVesselType),
        )
        .with_row_index()
    )
    model = cmdstanpy.CmdStanModel(stan_file=STAN_FILE)
    data = jsonize(
        {
            "N": len(msts),
            "N_lectin": len(msts["lectin"].cat.get_categories()),
            "N_mouse": len(msts["mouse"].cat.get_categories()),
            "N_vessel_type": len(msts["vessel_type"].cat.get_categories()),
            "N_lectin_vessel_type": len(
                msts["lectin_vessel_type"].cat.get_categories()
            ),
            "size": msts["size"],
            "y": msts["ln_y_norm_mean_std"],
            "lectin": msts["lectin"].to_physical() + 1,
            "mouse": msts["mouse"].to_physical() + 1,
            "vessel_type": msts["vessel_type"].to_physical() + 1,
            "lectin_vessel_type": msts["lectin_vessel_type"].to_physical() + 1,
        }
    )
    coords = {
        "lectin": msts["lectin"].cat.get_categories(),
        "mouse": msts["mouse"].cat.get_categories(),
        "vessel_type": msts["vessel_type"].cat.get_categories(),
        "lectin_vessel_type": msts["lectin_vessel_type"].cat.get_categories(),
        "observation": msts["index"],
    }
    dims = {
        "a_lectin": ["lectin"],
        "a_mouse": ["mouse"],
        "a_vessel_type": ["vessel_type"],
        "a_lectin_vessel_type": ["lectin_vessel_type"],
        "yrep": ["observation"],
        "y": ["observation"],
    }
    mcmc = model.sample(
        data=data,
        chains=4,
        iter_warmup=1000,
        iter_sampling=1000,
        adapt_delta=0.999,
        max_treedepth=11,
        seed=SEED,
    )
    idata = az.from_cmdstanpy(
        mcmc,
        posterior_predictive="yrep",
        observed_data=data,
        coords=coords,
        dims=dims,
    )
    print(az.summary(idata, var_names=["~yrep", "~free"], filter_vars="regex"))
    idata.to_netcdf(str(IDATA_FILE))


def analyse():
    msts = pl.read_csv(CONTOUR_FILE)
    idata = az.from_netcdf(IDATA_FILE)
    # Posterior predictive check
    for colorcol in [
        "mouse",
        "lectin",
        "vessel_type",
        "contour_in_vessel_type",
    ]:
        f, ax = resid_scatter(msts, idata, colorcol=colorcol)
        f.savefig(
            PLOT_DIR / f"resid_scatter_{colorcol}.svg",
            bbox_inches="tight",
        )
    parameter = "Relative glycocalyx intensity (standardized normalized log scale)"
    # vessel type figure
    lectins = ["wga", "lea"]
    vt_comps = [
        ("pa", "pea"),
        ("pa", "bp_a"),
        ("pea", "bp_a"),
        ("pv", "av"),
        ("pv", "bp_v"),
        ("av", "bp_v"),
    ]
    arterioles = ["pa", "pea", "bp_a"]
    venules = ["pv", "av", "bp_v"]
    ts = {}
    table = {}
    for lt in lectins:
        for vta, vtb in vt_comps:
            t = (
                idata.posterior["a_vessel_type"].sel(vessel_type=vta)
                + idata.posterior["a_lectin_vessel_type"].sel(
                    lectin_vessel_type=f"{lt}:{vta}"
                )
                - idata.posterior["a_vessel_type"].sel(vessel_type=vtb)
                - idata.posterior["a_lectin_vessel_type"].sel(
                    lectin_vessel_type=f"{lt}:{vtb}"
                )
            )
            k = (t > 0).mean().item()
            sp = max(k, 1 - k)
            name = (
                f"Effect difference: {vta} - {vtb}, lectin {lt}"
                f" (SP={round(sp, 2)})"
            )
            ts[name] = t
            contrast = f"{VESSEL_NAMES[vta]} - {VESSEL_NAMES[vtb]}"
            table[("vessel_effect", f"{parameter}, {lt.upper()}", contrast)] = t
        arteriole_effect, venule_effect = (
            (
                idata.posterior["a_vessel_type"].sel(vessel_type=vtypelist)
                + idata.posterior["a_lectin_vessel_type"].sel(
                    lectin_vessel_type=[f"{lt}:{vt}" for vt in vtypelist]
                )
            ).mean(dim=["vessel_type", "lectin_vessel_type"])
            for vtypelist in [arterioles, venules]
        )
        t = arteriole_effect - venule_effect
        k = (t > 0).mean().item()
        sp = max(k, 1 - k)
        name = (
            f"Average effect difference: arterioles - venules, lectin {lt}"
            f" (SP={round(sp, 2)})"
        )
        ts[name] = t
        table[("vessel_average", f"{parameter}, {lt.upper()}", "arterioles - venules")] = t
    f, ax = plt.subplots(figsize=[15, 8])
    export_ts(table, "vessel_effects.csv")
    ax = forestplot(ax, ts)
    f.savefig(PLOT_DIR / "vessel_effects.svg", bbox_inches="tight", dpi=300)
    # lectin figure
    ts = {}
    table = {}
    for vt in idata.posterior.coords["vessel_type"].values:
        wga = idata.posterior["a_lectin_vessel_type"].sel(
            lectin_vessel_type=f"wga:{vt}"
        )
        lea = idata.posterior["a_lectin_vessel_type"].sel(
            lectin_vessel_type=f"lea:{vt}"
        )
        t = wga - lea
        k = (t > 0).mean().item()
        sp = max(k, 1 - k)
        name = (
            "Average lectin effect difference: wga - lea, "
            f"vessel type {vt} (SP={round(sp, 2)})"
        )
        ts[name] = t
        vessel = VESSEL_NAMES.get(str(vt), str(vt))
        table[("lectin_interaction", f"{parameter}, {vessel}", "WGA - LEA")] = t
    for group, vtypelist in [("arterioles", arterioles), ("venules", venules)]:
        t = idata.posterior["a_lectin_vessel_type"].sel(
            lectin_vessel_type=[f"wga:{vt}" for vt in vtypelist]
        ).mean(dim=["lectin_vessel_type"]) - idata.posterior[
            "a_lectin_vessel_type"
        ].sel(lectin_vessel_type=[f"lea:{vt}" for vt in vtypelist]).mean(
            dim=["lectin_vessel_type"]
        )
        k = (t > 0).mean().item()
        sp = max(k, 1 - k)
        name = (
            "Average lectin effect difference: wga - lea, "
            f"{group} (SP={round(sp, 2)})"
        )
        ts[name] = t
        table[("lectin_interaction_average", f"{parameter}, {group}", "WGA - LEA")] = t
    f, ax = plt.subplots(figsize=[15, 8])
    export_ts(table, "lectin_effects.csv")
    ax = forestplot(ax, ts)
    f.savefig(PLOT_DIR / "lectin_effects.svg", bbox_inches="tight", dpi=300)


if __name__ == "__main__":
    if not (CONTOUR_FILE.exists() and PIXEL_FILE.exists()):
        prepare_data()
    if not IDATA_FILE.exists():
        fit()
    analyse()
