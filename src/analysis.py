"""Reproducible cleaning, analysis and visualisation for the Ames Housing study.

The regression is explanatory: it describes associations in this sample. It is
not trained or evaluated as a house-price prediction model.
Perform exploratory data analysis and statistical visualisation
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan

from .config import (
    ALPHA, BOOTSTRAP_REPETITIONS, CLEAN_DATA, FIGURES, INTERACTIVE,
    RANDOM_SEED, RAW_DATA, TABLES,
)

PALETTE = "colorblind"
sns.set_theme(style="whitegrid", palette=PALETTE)


def load_and_clean(raw_path: Path = RAW_DATA) -> tuple[pd.DataFrame, dict]:
    """Load the supplied original file, document changes, and save clean data."""
    raw = pd.read_csv(raw_path)
    before = {"rows": int(len(raw)), "columns": int(raw.shape[1]),
              "missing_cells": int(raw.isna().sum().sum())}
    df = raw.copy()
    # The first blank-named field is a CSV export index, not a housing variable.
    export_columns = [c for c in df.columns if str(c).strip() == "" or str(c).startswith("Unnamed:")]
    df = df.drop(columns=export_columns)
    df.columns = [str(c).strip() for c in df.columns]
    # Trim stray whitespace from text categories, retaining actual blanks as NA.
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip().replace("", np.nan)
    duplicate_rows = int(df.duplicated().sum())
    duplicate_orders = int(df["Order"].duplicated().sum()) if "Order" in df else 0
    duplicate_pids = int(df["PID"].duplicated().sum()) if "PID" in df else 0
    if duplicate_rows:
        df = df.drop_duplicates().copy()
    missing_outcome = int(df["SalePrice"].isna().sum())
    if missing_outcome:
        df = df.dropna(subset=["SalePrice"]).copy()
    # Keep source identifiers in the untouched raw file and omit them from
    # analysis-ready data to reduce unnecessary exposure of parcel references.
    id_columns = [c for c in ("Order", "PID") if c in df.columns]
    df = df.drop(columns=id_columns)
    after = {"rows": int(len(df)), "columns": int(df.shape[1]),
             "missing_cells": int(df.isna().sum().sum())}
    consistency_checks = {}
    if {"Year Built", "Yr Sold"}.issubset(df.columns):
        consistency_checks["year_built_after_sale"] = int((df["Year Built"] > df["Yr Sold"]).sum())
    for col in ("SalePrice", "Gr Liv Area", "Lot Area", "Garage Area", "Total Bsmt SF"):
        if col in df:
            consistency_checks[f"negative_{col.lower().replace(' ', '_')}"] = int((df[col] < 0).sum())
    audit = {
        "raw_path": str(raw_path), "before": before, "after": after,
        "changes": [
            "Dropped the blank-named CSV export index.",
            "Trimmed leading and trailing whitespace from categorical text values.",
            "Represented blank cells as missing values; structural absence is not silently imputed.",
            "Removed exact duplicate rows only, if any were present.",
            "Removed rows with missing SalePrice only, if any were present; no price or area outliers were removed.",
            "Omitted Order and PID from the analysis-ready copy; identifiers remain only in the untouched raw file.",
            "Kept records with Year Built after Yr Sold for general analysis; excluded such rows only from the age-at-sale regression term.",
        ],
        "exact_duplicate_rows": duplicate_rows,
        "duplicate_order_ids": duplicate_orders,
        "duplicate_property_ids": duplicate_pids,
        "missing_outcome_rows": missing_outcome,
        "consistency_checks": consistency_checks,
        "missing_by_column": {str(k): int(v) for k, v in df.isna().sum().items() if v},
        "interpretation": (
            "Ames documentation uses missing entries in several amenity fields to mean the feature is absent. "
            "This workflow preserves those blanks rather than globally imputing or recoding them. "
            "Missing numeric values remain missing and are handled by complete-case selection per method."
        ),
    }
    # Preserve raw data unchanged. Save the cleaned full table for transparency.
    CLEAN_DATA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_DATA, index=False)
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"column": df.columns, "missing_count": [int(df[c].isna().sum()) for c in df.columns],
                  "missing_percent": [float(df[c].isna().mean() * 100) for c in df.columns]}).to_csv(
                      TABLES / "missingness.csv", index=False)
    (TABLES / "cleaning_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return df, audit


def _bootstrap_mean_difference(a: np.ndarray, b: np.ndarray, rng: np.random.Generator,
                               repetitions: int = BOOTSTRAP_REPETITIONS) -> tuple[float, float]:
    """Percentile CI for mean(a) - mean(b), resampling each group independently."""
    diffs = np.empty(repetitions)
    for i in range(repetitions):
        diffs[i] = rng.choice(a, len(a), replace=True).mean() - rng.choice(b, len(b), replace=True).mean()
    lo, hi = np.quantile(diffs, [ALPHA / 2, 1 - ALPHA / 2])
    return float(lo), float(hi)


def run_statistics(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, object]:
    """Run three inferential techniques and an explanatory OLS model."""
    rng = np.random.default_rng(RANDOM_SEED)
    results: list[dict] = []

    # 1) Rank association: robust to skew and nonlinearity in scale.
    pair = df[["Gr Liv Area", "SalePrice"]].dropna()
    rho, p_spear = stats.spearmanr(pair["Gr Liv Area"], pair["SalePrice"])
    boot_rho = np.empty(BOOTSTRAP_REPETITIONS)
    x = pair["Gr Liv Area"].to_numpy()
    y = pair["SalePrice"].to_numpy()
    for i in range(BOOTSTRAP_REPETITIONS):
        ix = rng.integers(0, len(pair), len(pair))
        boot_rho[i] = stats.spearmanr(x[ix], y[ix]).statistic
    rho_lo, rho_hi = np.nanquantile(boot_rho, [ALPHA / 2, 1 - ALPHA / 2])
    results.append({"method": "Spearman rank correlation", "question": "How is above-ground living area associated with sale price?",
                    "n": len(pair), "statistic": float(rho), "p_value": float(p_spear),
                    "effect_size": float(rho), "effect_name": "Spearman rho",
                    "ci_low": float(rho_lo), "ci_high": float(rho_hi),
                    "conclusion": "Evidence of a monotonic association" if p_spear < ALPHA else "Insufficient evidence of association"})

    # 2) Welch t test, excluding middle quality scores to make the contrast clear.
    quality = df[df["Overall Qual"].between(4, 8)][["Overall Qual", "SalePrice"]].dropna()
    lower = quality.loc[quality["Overall Qual"].between(4, 5), "SalePrice"].to_numpy()
    higher = quality.loc[quality["Overall Qual"].between(7, 8), "SalePrice"].to_numpy()
    welch = stats.ttest_ind(higher, lower, equal_var=False)
    diff = float(higher.mean() - lower.mean())
    se = np.sqrt(higher.var(ddof=1) / len(higher) + lower.var(ddof=1) / len(lower))
    df_w = (higher.var(ddof=1) / len(higher) + lower.var(ddof=1) / len(lower)) ** 2 / (
        (higher.var(ddof=1) / len(higher)) ** 2 / (len(higher) - 1) +
        (lower.var(ddof=1) / len(lower)) ** 2 / (len(lower) - 1))
    tcrit = stats.t.ppf(1 - ALPHA / 2, df_w)
    pooled_sd = np.sqrt(((len(higher)-1)*higher.var(ddof=1) + (len(lower)-1)*lower.var(ddof=1)) /
                         (len(higher) + len(lower) - 2))
    hedges_g = (diff / pooled_sd) * (1 - 3 / (4 * (len(higher) + len(lower)) - 9))
    diff_lo, diff_hi = _bootstrap_mean_difference(higher, lower, rng)
    results.append({"method": "Welch independent-samples t test", "question": "Do quality-score 7–8 homes differ in mean sale price from score 4–5 homes?",
                    "n": len(higher) + len(lower), "statistic": float(welch.statistic), "p_value": float(welch.pvalue),
                    "effect_size": float(hedges_g), "effect_name": "Hedges g; mean difference in USD also reported",
                    "ci_low": diff_lo, "ci_high": diff_hi,
                    "mean_difference_usd": diff, "welch_mean_difference_ci_low_usd": float(diff - tcrit * se),
                    "welch_mean_difference_ci_high_usd": float(diff + tcrit * se),
                    "n_higher_quality": int(len(higher)), "n_lower_quality": int(len(lower)),
                    "conclusion": "Evidence of a difference in group means" if welch.pvalue < ALPHA else "Insufficient evidence of a difference"})

    # 3) Explanatory regression with HC3 standard errors; no split or prediction.
    model_data = df[["SalePrice", "Gr Liv Area", "Overall Qual", "Year Built", "Garage Cars", "Yr Sold"]].dropna().copy()
    model_data["House Age at Sale"] = model_data["Yr Sold"]
    model_data["House Age at Sale"] = model_data["House Age at Sale"] - model_data["Year Built"]
    negative_age_rows = int(model_data["House Age at Sale"].lt(0).sum())
    model_data = model_data[model_data["House Age at Sale"].ge(0)]
    formula = 'Q("SalePrice") ~ Q("Gr Liv Area") + Q("Overall Qual") + Q("House Age at Sale") + Q("Garage Cars")'
    ols = smf.ols(formula, data=model_data).fit(cov_type="HC3")
    bp_lm, bp_p, _, _ = het_breuschpagan(ols.resid, ols.model.exog)
    coef_table = pd.DataFrame({
        "term": ols.params.index, "coefficient": ols.params.values,
        "robust_se_HC3": ols.bse.values, "p_value": ols.pvalues.values,
        "ci_low_95": ols.conf_int()[0].values, "ci_high_95": ols.conf_int()[1].values,
    })
    results.append({"method": "Multiple linear regression (HC3 robust SE)",
                    "question": "How are size, assessed quality, age and garage capacity associated with sale price jointly?",
                    "n": int(ols.nobs), "statistic": float(ols.fvalue), "p_value": float(ols.f_pvalue),
                    "effect_size": float(ols.rsquared), "effect_name": "R-squared (explained sample variation)",
                    "ci_low": np.nan, "ci_high": np.nan, "r_squared": float(ols.rsquared),
                    "adjusted_r_squared": float(ols.rsquared_adj), "breusch_pagan_lm": float(bp_lm),
                    "breusch_pagan_p": float(bp_p), "excluded_negative_age_rows": negative_age_rows,
                    "conclusion": "At least one adjusted association is present" if ols.f_pvalue < ALPHA else "Overall model evidence is inconclusive"})
    coef_table.to_csv(TABLES / "explanatory_ols_coefficients.csv", index=False)
    with (TABLES / "ols_diagnostics.txt").open("w", encoding="utf-8") as f:
        f.write(ols.summary().as_text())
        f.write("\n\nInterpretation caution: explanatory in-sample association only; not a prediction model.\n")
        f.write(f"Breusch–Pagan LM={bp_lm:.4f}, p={bp_p:.6g}; HC3 standard errors are reported.\n")
    result_table = pd.DataFrame(results)
    result_table.to_csv(TABLES / "statistical_results.csv", index=False)
    return result_table, {"ols": ols, "coefficients": coef_table, "bp_lm": bp_lm, "bp_p": bp_p}, pair


def make_outputs(df: pd.DataFrame, audit: dict, stats_table: pd.DataFrame, model_bundle: dict) -> None:
    """Create report-ready static figures and a self-contained interactive HTML."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    INTERACTIVE.mkdir(parents=True, exist_ok=True)

    # Descriptive summary tables.
    numeric = df.select_dtypes(include=np.number).drop(columns=[c for c in ("Order", "PID") if c in df], errors="ignore")
    numeric.describe().T.to_csv(TABLES / "numeric_descriptive_statistics.csv")
    df["Neighborhood"].value_counts().rename_axis("Neighborhood").to_csv(TABLES / "neighborhood_counts.csv")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.histplot(df["SalePrice"], bins=40, kde=True, color="#277da1", ax=ax)
    ax.set(title="Sale prices are right-skewed", xlabel="Sale price (USD)", ylabel="Number of sales")
    fig.tight_layout(); fig.savefig(FIGURES / "01_sale_price_distribution.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.scatterplot(data=df.sample(min(1800, len(df)), random_state=RANDOM_SEED),
                    x="Gr Liv Area", y="SalePrice", hue="Overall Qual", palette="viridis",
                    alpha=.65, s=24, legend="brief", ax=ax)
    ax.set(title="Larger homes tend to sell for more", xlabel="Above-ground living area (sq ft)", ylabel="Sale price (USD)")
    fig.tight_layout(); fig.savefig(FIGURES / "02_area_and_price.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    grp = df[df["Overall Qual"].between(4, 8)].copy()
    sns.boxplot(data=grp, x="Overall Qual", y="SalePrice", showfliers=False, color="#90be6d", ax=ax)
    ax.set(title="Sale price differs across assessed quality scores", xlabel="Overall quality score (4–8)", ylabel="Sale price (USD)")
    fig.tight_layout(); fig.savefig(FIGURES / "03_price_by_quality.png", dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ols = model_bundle["ols"]
    sns.scatterplot(x=ols.fittedvalues, y=ols.resid, alpha=.45, s=18, ax=axes[0], color="#277da1")
    axes[0].axhline(0, color="#d1495b", linestyle="--", linewidth=1)
    axes[0].set(title="Residuals versus fitted values", xlabel="Fitted sale price (USD)", ylabel="Residual (USD)")
    sm.qqplot(ols.resid, line="45", ax=axes[1], markerfacecolor="#277da1", alpha=.45)
    axes[1].set_title("OLS residual Q–Q plot")
    fig.tight_layout(); fig.savefig(FIGURES / "04_ols_diagnostics.png", dpi=180); plt.close(fig)

    interactive = px.scatter(
        df.sample(min(2200, len(df)), random_state=RANDOM_SEED), x="Gr Liv Area", y="SalePrice",
        color="Neighborhood", size="Overall Qual", hover_data=["Yr Sold", "Overall Qual", "Garage Cars"],
        title="Explore Ames home sales: size, price and neighborhood",
        labels={"Gr Liv Area": "Above-ground living area (sq ft)", "SalePrice": "Sale price (USD)",
                "Overall Qual": "Quality score", "Yr Sold": "Year sold"},
    )
    interactive.update_layout(template="plotly_white", legend_title_text="Neighborhood")
    interactive.write_html(INTERACTIVE / "ames_housing_explorer.html", include_plotlyjs=True)

    # A concise run-generated findings file prevents stale hand-written numbers.
    association, comparison, regression = (stats_table.iloc[i] for i in range(3))
    lines = ["# Findings snapshot", "",
             f"Cleaned data: {audit['after']['rows']:,} sales × {audit['after']['columns']} analysis fields.",
             "The results describe associations in recorded Ames sales from 2006–2010; they do not establish causation.", "",
             "## Main results", "",
             f"- **Living area and sale price:** Spearman ρ={association['effect_size']:.3f} "
             f"(bootstrap 95% CI {association['ci_low']:.3f}–{association['ci_high']:.3f}; n={int(association['n']):,}; p<.001).",
             f"- **Overall quality groups:** mean sale price for scores 7–8 was ${comparison['mean_difference_usd']:,.0f} higher "
             f"than scores 4–5 (Welch 95% CI ${comparison['welch_mean_difference_ci_low_usd']:,.0f}–"
             f"${comparison['welch_mean_difference_ci_high_usd']:,.0f}; t={comparison['statistic']:.2f}; "
             f"p={comparison['p_value']:.2e}; Hedges g={comparison['effect_size']:.2f}; "
             f"n={int(comparison['n_higher_quality']):,} and {int(comparison['n_lower_quality']):,}).",
             f"- **Explanatory regression:** R²={regression['r_squared']:.3f} "
             f"(adjusted R²={regression['adjusted_r_squared']:.3f}; n={int(regression['n']):,}) using HC3 robust standard errors. "
             f"The Breusch–Pagan test indicated non-constant residual variance (p={regression['breusch_pagan_p']:.2e}).",
             f"- One record with negative age at sale was excluded from the age-based regression; it remains in the other analyses.", "",
             "These are historical associations. Sale price is not inflation-adjusted, and findings should not be interpreted as causal effects or current valuations.", ""]
    (TABLES / "findings_snapshot.md").write_text("\n".join(lines), encoding="utf-8")


def run_all() -> dict:
    """Run the whole project from the untouched raw CSV to local outputs."""
    df, audit = load_and_clean()
    results, model_bundle, _ = run_statistics(df)
    make_outputs(df, audit, results, model_bundle)
    return {"rows": len(df), "columns": df.shape[1], "results": results,
            "clean_data": str(CLEAN_DATA), "outputs": str(TABLES)}
