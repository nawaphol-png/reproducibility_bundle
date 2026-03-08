import pandas as pd
import numpy as np
from pathlib import Path
import os
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
PARENT_XLSX = ROOT / "dataset" / "DataSetADHD300_Parent V1.0.xlsx"
TEACHER_XLSX = ROOT / "dataset" / "DataSetADHD300_Teacher V1.0.xlsx"
OUT_CSV = ROOT / "simple_baselines_results.csv"


def get_snap_cols(df: pd.DataFrame) -> list[str]:
    return sorted(
        [
            c
            for c in df.columns
            if any(x in c.lower() for x in ["inatt", "hyp", "odd"]) and c[-1].isdigit()
        ]
    )


def load_dataset() -> tuple[pd.DataFrame, list[str], list[str]]:
    df_p = pd.read_excel(PARENT_XLSX)
    df_t = pd.read_excel(TEACHER_XLSX)
    df_p["ID"] = df_p["ID"].astype(str)
    df_t["ID"] = df_t["ID"].astype(str)

    snap_cols = get_snap_cols(df_p)
    p_cols = [f"{c}_P" for c in snap_cols]
    t_cols = [f"{c}_T" for c in snap_cols]

    df_p = df_p[["ID"] + snap_cols].copy()
    df_t = df_t[["ID"] + snap_cols].copy()
    df_p.columns = ["ID"] + p_cols
    df_t.columns = ["ID"] + t_cols

    df = pd.merge(df_p, df_t, on="ID", how="inner")
    df[p_cols] = df[p_cols].apply(pd.to_numeric, errors="coerce")
    df[t_cols] = df[t_cols].apply(pd.to_numeric, errors="coerce")

    n_items = len(snap_cols)
    df["Total_P"] = df[p_cols].mean(axis=1) * n_items
    df["Total_T"] = df[t_cols].mean(axis=1) * n_items
    df["Consensus"] = (df["Total_P"] + df["Total_T"]) / 2

    return df, p_cols, t_cols


def summarize(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float) * 100
    return float(arr.mean()), float(arr.std(ddof=1))


def main() -> None:
    df, p_cols, t_cols = load_dataset()
    global_tau = np.percentile(df["Consensus"].dropna(), 60)
    y_global = (df["Consensus"] > global_tau).astype(int).values

    x_parent = df[p_cols].values
    x_teacher = df[t_cols].values

    overall = {"Parent-only threshold rule": [], "Teacher-only threshold rule": []}
    by_bin = {
        "Parent-only threshold rule": {"Low": [], "Medium": [], "High": []},
        "Teacher-only threshold rule": {"Low": [], "Medium": [], "High": []},
    }
    teacher_low = []
    teacher_high = []

    splitter = StratifiedShuffleSplit(n_splits=10, test_size=0.15, random_state=1)

    for train_idx, test_idx in splitter.split(df[["Consensus"]].values, y_global):
        train = df.iloc[train_idx]
        test = df.iloc[test_idx]

        p_tau = np.percentile(train["Total_P"].dropna(), 60)
        t_tau = np.percentile(train["Total_T"].dropna(), 60)
        ref_tau = np.percentile(train["Consensus"].dropna(), 60)
        y_test = (test["Consensus"] > ref_tau).astype(int).values

        pred_parent = (test["Total_P"] > p_tau).astype(int).values
        pred_teacher = (test["Total_T"] > t_tau).astype(int).values

        overall["Parent-only threshold rule"].append(accuracy_score(y_test, pred_parent))
        overall["Teacher-only threshold rule"].append(accuracy_score(y_test, pred_teacher))

        # Training-set disagreement bins only.
        imputer = SimpleImputer(strategy="mean")
        xp_train = imputer.fit_transform(x_parent[train_idx])
        xt_train = imputer.transform(x_teacher[train_idx])
        xp_test = imputer.transform(x_parent[test_idx])
        xt_test = imputer.transform(x_teacher[test_idx])

        scaler_p = StandardScaler().fit(xp_train)
        scaler_t = StandardScaler().fit(xt_train)
        d_train = np.mean(
            np.abs(scaler_p.transform(xp_train) - scaler_t.transform(xt_train)), axis=1
        )
        d_test = np.mean(
            np.abs(scaler_p.transform(xp_test) - scaler_t.transform(xt_test)), axis=1
        )

        low_th = np.percentile(d_train, 33)
        high_th = np.percentile(d_train, 67)
        bins = np.where(d_test > high_th, "High", np.where(d_test > low_th, "Medium", "Low"))

        for level in ["Low", "Medium", "High"]:
            mask = bins == level
            by_bin["Parent-only threshold rule"][level].append(
                accuracy_score(y_test[mask], pred_parent[mask])
            )
            by_bin["Teacher-only threshold rule"][level].append(
                accuracy_score(y_test[mask], pred_teacher[mask])
            )

        teacher_low.append(accuracy_score(y_test[bins == "Low"], pred_teacher[bins == "Low"]))
        teacher_high.append(accuracy_score(y_test[bins == "High"], pred_teacher[bins == "High"]))

    rows = []
    for baseline in ["Parent-only threshold rule", "Teacher-only threshold rule"]:
        overall_mean, overall_sd = summarize(overall[baseline])
        low_mean, low_sd = summarize(by_bin[baseline]["Low"])
        med_mean, med_sd = summarize(by_bin[baseline]["Medium"])
        high_mean, high_sd = summarize(by_bin[baseline]["High"])
        rows.append(
            {
                "baseline": baseline,
                "overall_mean": round(overall_mean, 1),
                "overall_sd": round(overall_sd, 1),
                "low_mean": round(low_mean, 1),
                "low_sd": round(low_sd, 1),
                "medium_mean": round(med_mean, 1),
                "medium_sd": round(med_sd, 1),
                "high_mean": round(high_mean, 1),
                "high_sd": round(high_sd, 1),
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CSV, index=False)

    teacher_low = np.asarray(teacher_low)
    teacher_high = np.asarray(teacher_high)
    diff = teacher_low - teacher_high
    cohen_d = float(diff.mean() / diff.std(ddof=1))
    t_p = float(stats.ttest_rel(teacher_low, teacher_high).pvalue)
    w_p = float(stats.wilcoxon(teacher_low, teacher_high).pvalue)

    print(out_df.to_string(index=False))
    print(
        "\nTeacher-only threshold rule low vs high disagreement:"
        f" paired t p={t_p:.4f}, Wilcoxon p={w_p:.4f}, Cohen's d={cohen_d:.2f}"
    )
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()
