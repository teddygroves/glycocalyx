import polars as pl


def get_sign_probability(arr):
    prob_gt_zero = (arr > 0).mean().item()
    return prob_gt_zero if prob_gt_zero > 0.5 else 1 - prob_gt_zero


def standardise(expr: pl.Expr):
    return (expr - expr.mean()) / expr.std()


def get_ln_mean(df: pl.DataFrame) -> pl.Series:
    group = df.group_by("mouse", "vessel_type")
    mean = group.agg(pl.col("ln_y").mean().alias("mean"))
    return df.join(mean.filter(vessel_type="pa"), on="mouse")["mean"]
