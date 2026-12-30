#!/usr/bin/env python3
"""Summarize the held-out MPI-LEMON age predictions. Requires NumPy and pandas."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

FOLD = ["repeat", "outer_fold"]
KEY = FOLD + ["subject_id"]
METHODS = {
    "harm_smri_sel1se": "sMRI harmonic PCA", "harm_fmri_sel1se": "rs-fMRI harmonic PCA",
    "harm_eeg_sel1se": "EEG harmonic PCA", "lb_pca_sel1se": "Multimodal harmonic PCA",
    "gemf_shared_sel1se": "GEMF (shared)", "gemf_full_sel1se": "GEMF (full)",
    "conv_pca_sel1se": "Conventional PCA", "conv_ridge": "Conventional ridge",
    "sex_only": "Sex-only reference",
}
DIRS = ["pca_rankselect_1se_age_LPS", "gemf_rankselect_1se_age_LPS"]
BANDS = {22.5: 70, 27.5: 53, 32.5: 10, 37.5: 1, 57.5: 3, 62.5: 15, 67.5: 20, 72.5: 13, 77.5: 3}


def read_predictions(results, audit=None):
    def read(src):
        return pd.read_csv(src, dtype={"subject_id": str}).query("outcome == 'age_mid'").copy()

    if audit is None:
        d = pd.concat([read(results / name / "outercv_predictions.csv") for name in DIRS])
    elif audit.suffix.lower() == ".zip":
        with ZipFile(audit) as z, z.open("age_predictions/age_predictions_used.csv") as f:
            d = read(f)
    else:
        d = read(audit)
    d["subject_id"] = d.subject_id.str.strip().str.replace(r"^sub-", "", regex=True).str.zfill(6)
    if d[KEY + ["method"]].isna().any().any() or not np.isfinite(d[["y_true", "pred", "pred_base"]]).all().all():
        raise ValueError("Missing or invalid prediction fields")
    if set(d.method) != set(METHODS) - {"sex_only"} or d.duplicated(KEY + ["method"]).any():
        raise ValueError("Unexpected methods or duplicate predictions")
    if (d.groupby(KEY).size() != 8).any() or (d.groupby(KEY).pred_base.nunique() != 1).any():
        raise ValueError("Methods must share test participants, splits and sex-only predictions")
    p = d.drop_duplicates(KEY).copy()
    if p.duplicated(["repeat", "subject_id"]).any() or (p.groupby("subject_id").y_true.nunique() != 1).any():
        raise ValueError("Inconsistent participant records")
    if (p.drop_duplicates("subject_id").y_true.value_counts().to_dict() != BANDS or
            set(p["repeat"]) != set(range(1, 6)) or not p.groupby("repeat").size().eq(188).all() or
            not p.groupby("repeat").outer_fold.apply(lambda x: set(x) == set(range(1, 6))).all()):
        raise ValueError("Expected the paper's cohort and five repeats of five folds")
    if "age_group" in d and not np.array_equal(d.age_group, np.where(d.y_true <= 37.5, "younger", "older")):
        raise ValueError("Age labels disagree with midpoints")
    # Each of the eight imaging rows carries the same baseline. Keep one copy.
    p["method"], p["pred"] = "sex_only", p.pred_base
    return pd.concat([d, p], ignore_index=True)


def summarize(d, keys):
    rows = []
    for key, part in d.groupby(keys + ["method"]):
        for group, x in [("all", part), ("younger", part[part.y_true <= 37.5]),
                         ("older", part[part.y_true >= 57.5])]:
            y, pred, base = x[["y_true", "pred", "pred_base"]].to_numpy(float).T
            if len(np.unique(y)) < 2 or len(np.unique(pred)) < 2:
                raise ValueError(f"Undefined correlation in {key}, {group}")
            r = np.corrcoef(y, pred)[0, 1]
            rmse = np.sqrt(np.mean((y - pred) ** 2))
            delta = np.nan
            if group == "all":
                delta = (np.sum((y - base) ** 2) - np.sum((y - pred) ** 2)) / np.sum((y - y.mean()) ** 2)
            rows.append((*key, group, len(y), r, rmse, delta))
    scores = pd.DataFrame(rows, columns=keys + ["method", "group", "n", "r", "rmse_years", "delta_r2_all"])
    # Equal weights. Keep the precision available from saved predictions until display.
    out = scores.groupby(["method", "group"], sort=False).agg(
        units=("r", "size"), mean_r=("r", "mean"), sd_r=("r", "std"),
        mean_rmse_years=("rmse_years", "mean"), sd_rmse_years=("rmse_years", "std"))
    out = out.reindex(pd.MultiIndex.from_product([list(METHODS), ["all", "younger", "older"]],
                                                names=["method", "group"])).reset_index()
    out.insert(1, "representation", out.method.map(METHODS))
    out.insert(3, "participants", out.group.map({"all": 188, "younger": 134, "older": 54}))
    return scores, out


def run(results, audit, outdir):
    d = read_predictions(results, audit)
    folds, main = summarize(d, FOLD)
    repeats, sensitivity = summarize(d, ["repeat"])
    counts = folds[folds.method == "sex_only"].pivot(index=FOLD, columns="group", values="n")
    counts = counts[["all", "younger", "older"]].reset_index()
    outdir.mkdir(parents=True, exist_ok=True)
    for name, frame in [("age_25fold_summary", main), ("age_5repeat_sensitivity", sensitivity),
                        ("age_by_fold", folds), ("age_by_repeat", repeats), ("fold_counts", counts)]:
        frame.to_csv(outdir / (name + ".csv"), index=False, float_format="%.12f")
    print(main.round(3).to_string(index=False))
    print(f"Saved five CSV files in {outdir}")
    return d, folds, main


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--results", type=Path, default=Path("results"), help="Parent of the two rank-selection folders")
    source.add_argument("--audit", type=Path, help="Alternative input, December audit ZIP or age_predictions_used.csv")
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    run(args.results, args.audit, args.outdir)
