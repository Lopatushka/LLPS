"""Per-metric comparison of conditions: SuperPlots and replicate-aware tests.

Used by METRICS.ipynb. Input: the aggregated_data.csv of each condition and
replicate (one row per cell, written by agg.py).

Statistics follow the SuperPlot approach (Lord et al., J Cell Biol 2020):
cells from one replicate are not independent, so the test that decides
significance is done on the means of replicates (n = number of replicates):
`friedman_tests` (does any condition differ?) and `replicate_tests` (each
condition vs the reference, Dunnett). Same method as the DNA fiber project.
Cell-level tests are descriptive only.
"""

from itertools import combinations
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests


# =====================================================
# 1. LOADING AND DESIGN
# =====================================================

def load_conditions(data):
    """Concatenate the aggregated_data.csv files listed in `data`.

    `data` is a list of dicts with keys "condition", "path" and optionally
    "replicate" (default "1"). Adds the columns `condition` (ordered as in
    `data`) and `replicate` (string) in front of the agg.py columns.
    """
    frames = []
    for item in data:
        df = pd.read_csv(item["path"])
        df.insert(0, "condition", item["condition"])
        df.insert(1, "replicate", str(item.get("replicate", "1")))
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    order = list(dict.fromkeys(item["condition"] for item in data))
    df["condition"] = pd.Categorical(df["condition"], categories=order, ordered=True)
    return df


def design_table(df):
    """Cells per condition x replicate, plus totals and cells without foci."""
    counts = df.pivot_table(index="condition", columns="replicate", values="image_id",
                            aggfunc="count", observed=True, fill_value=0)
    counts.columns = [f"rep {c}" for c in counts.columns]
    grouped = df.groupby("condition", observed=True)
    counts["n_replicates"] = grouped["replicate"].nunique()
    counts["n_cells"] = grouped.size()
    counts["cells_without_foci"] = grouped["n_foci"].apply(lambda s: int((s == 0).sum()))
    return counts


def check_design(df, min_replicates=3):
    """Print warnings about the experimental design; return the test level used.

    Returns "replicates" if every condition has >= 2 replicates (replicate-level
    test possible), otherwise "cells".
    """
    n_rep = df.groupby("condition", observed=True)["replicate"].nunique()
    if (n_rep < 2).any():
        print("WARNING: some conditions have only one replicate: "
              f"{', '.join(map(str, n_rep[n_rep < 2].index))}.\n"
              "  Replicate-level tests are impossible. Only cell-level tests are\n"
              "  computed: their p-values treat every cell as independent and\n"
              "  overstate significance. Use them as descriptive only.")
        return "cells"
    if (n_rep < min_replicates).any():
        print(f"WARNING: some conditions have fewer than {min_replicates} replicates: "
              f"{', '.join(map(str, n_rep[n_rep < min_replicates].index))}.\n"
              "  Replicate-level tests have very little power.")
    else:
        print(f"Design OK: every condition has >= {min_replicates} replicates.")
    return "replicates"


def apply_min_foci(df, min_foci):
    """Set a metric to NaN in cells with fewer foci than needed for it.

    `min_foci` maps metric -> minimum n_foci, e.g. {"size_gini": 4}.
    """
    df = df.copy()
    for metric, k in min_foci.items():
        if metric in df.columns:
            df.loc[df["n_foci"] < k, metric] = np.nan
    return df


def missing_table(df, metrics):
    """Fraction of cells with no value (NaN) per metric and condition."""
    present = [m for m in metrics if m in df.columns]
    return (df.groupby("condition", observed=True)[present]
              .agg(lambda s: s.isna().mean())
              .T.round(2))


# =====================================================
# 2. EFFECT SIZES
# =====================================================

def cliffs_delta(x, y):
    """Cliff's delta = P(x > y) - P(x < y), from -1 to 1. 0 = no difference.

    Rank-based: insensitive to outliers and to the scale of the metric.
    Conventional thresholds for |delta|: 0.15 small, 0.33 medium, 0.47 large.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) == 0 or len(y) == 0:
        return np.nan
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic  # U of x
    return 2 * u / (len(x) * len(y)) - 1


def _replicate_arrays(df, condition, metric):
    sub = df[df["condition"] == condition]
    return [g[metric].dropna().to_numpy(float)
            for _, g in sub.groupby("replicate") if g[metric].notna().any()]


def hierarchical_bootstrap_ratio(arrays_a, arrays_b, n_boot=1000, ci=95, seed=0):
    """CI of median(a) / median(b) by two-level bootstrap.

    Each iteration resamples replicates with replacement, then cells within each
    chosen replicate, so the CI includes replicate-to-replicate variability.
    With one replicate it reduces to an ordinary cell bootstrap.
    """
    rng = np.random.default_rng(seed)

    def resample(arrays):
        picks = rng.integers(len(arrays), size=len(arrays))
        return np.median(np.concatenate(
            [rng.choice(arrays[i], size=len(arrays[i])) for i in picks]))

    ratios = np.empty(n_boot)
    for k in range(n_boot):
        mb = resample(arrays_b)
        ratios[k] = resample(arrays_a) / mb if mb != 0 else np.nan
    ratios = ratios[np.isfinite(ratios)]
    if len(ratios) < n_boot / 2:  # reference median often 0: ratio meaningless
        return np.nan, np.nan
    half = (100 - ci) / 2
    return tuple(np.percentile(ratios, [half, 100 - half]))


# =====================================================
# 3. TESTS
# =====================================================

def comparison_pairs(conditions, reference=None, mode="vs_reference"):
    """(condition, baseline) pairs: each vs the reference ("vs_reference"),
    every pair ("all_pairs"), or an explicit list of (condition, baseline)
    tuples, e.g. [("MGS3", "WT"), ("WT, Apt.3", "WT, NC")]."""
    conditions = list(conditions)
    if isinstance(mode, (list, tuple)):
        pairs = [tuple(map(str, p)) for p in mode]
        unknown = sorted({c for p in pairs for c in p} - set(map(str, conditions)))
        if unknown:
            raise ValueError(f"unknown condition(s) in COMPARISONS: {unknown}; "
                             f"conditions are {conditions}")
        if any(len(p) != 2 or p[0] == p[1] for p in pairs):
            raise ValueError("each comparison must be a pair of two different conditions")
        return pairs
    if mode == "vs_reference":
        reference = conditions[0] if reference is None else reference
        if reference not in conditions:
            raise ValueError(f"reference {reference!r} is not one of {conditions}")
        return [(c, reference) for c in conditions if c != reference]
    if mode == "all_pairs":
        return [(b, a) for a, b in combinations(conditions, 2)]
    raise ValueError('mode must be "vs_reference", "all_pairs" or a list of pairs')


def compare_metrics(df, metrics, pairs, n_boot=1000, seed=0):
    """One row per metric x comparison with medians, effect sizes and p-values.

    p_replicates : Welch t-test on replicate medians (needs >= 2 replicates per
                   condition). The test to use for conclusions.
    p_cells      : Mann-Whitney U on all cells (descriptive: cells of one
                   replicate are not independent).
    p_dunnett    : Dunnett's test on replicate medians, every condition vs the
                   shared baseline (only when all pairs have the same baseline,
                   i.e. COMPARISONS = "vs_reference"). Already corrected for the
                   comparisons within a metric (family-wise error).
    q_*          : Benjamini-Hochberg FDR over all metrics x comparisons
                   (for q_dunnett: BH over metrics of the Dunnett-adjusted p).
    p_dunnett_cells : Dunnett's test on all cells (descriptive, like p_cells);
                   usable with a single replicate.
    """
    rows = []
    for metric in metrics:
        if metric not in df.columns:
            warnings.warn(f"{metric} not in the data; skipped")
            continue
        for a, b in pairs:
            xa = df.loc[df["condition"] == a, metric].dropna()
            xb = df.loc[df["condition"] == b, metric].dropna()
            reps_a = _replicate_arrays(df, a, metric)
            reps_b = _replicate_arrays(df, b, metric)
            ra = np.array([np.median(r) for r in reps_a])
            rb = np.array([np.median(r) for r in reps_b])

            row = dict(metric=metric, condition=a, baseline=b,
                       n_rep=len(ra), n_rep_baseline=len(rb),
                       n_cells=len(xa), n_cells_baseline=len(xb),
                       median=xa.median(), median_baseline=xb.median())
            row["ratio"] = (row["median"] / row["median_baseline"]
                            if row["median_baseline"] else np.nan)
            if len(xa) and len(xb):
                row["ratio_ci_low"], row["ratio_ci_high"] = hierarchical_bootstrap_ratio(
                    reps_a, reps_b, n_boot=n_boot, seed=seed)
                row["cliffs_delta"] = cliffs_delta(xa, xb)
                row["p_cells"] = stats.mannwhitneyu(xa, xb, alternative="two-sided").pvalue
            else:
                row.update(ratio_ci_low=np.nan, ratio_ci_high=np.nan,
                           cliffs_delta=np.nan, p_cells=np.nan)
            if len(ra) >= 2 and len(rb) >= 2:
                row["p_replicates"] = stats.ttest_ind(ra, rb, equal_var=False).pvalue
            else:
                row["p_replicates"] = np.nan
            rows.append(row)

    res = pd.DataFrame(rows)
    res["p_dunnett"] = dunnett_vs_reference(df, res, pairs, level="replicates")
    res["p_dunnett_cells"] = dunnett_vs_reference(df, res, pairs, level="cells")
    for p in ("p_replicates", "p_cells", "p_dunnett", "p_dunnett_cells"):
        q = p.replace("p_", "q_")
        res[q] = np.nan
        ok = res[p].notna()
        if ok.any():
            res.loc[ok, q] = multipletests(res.loc[ok, p], method="fdr_bh")[1]
    return res


def dunnett_vs_reference(df, res, pairs, level="replicates"):
    """Dunnett-adjusted p-values for the rows of `res` (compare_metrics output).

    Dunnett's test compares every condition with one control, using the pooled
    variance of all groups, and controls the family-wise error over those
    comparisons. level="replicates" runs it on replicate medians (every
    condition needs >= 2 replicates); level="cells" runs it on all cells
    (descriptive: cells are not independent). Returns NaN where it cannot run:
    the pairs don't share one baseline ("all_pairs" / custom list), or too few
    values.
    """
    p = pd.Series(np.nan, index=res.index)
    baselines = {b for _, b in pairs}
    if res.empty or len(baselines) != 1:
        return p
    ref = baselines.pop()
    for metric, rows in res.groupby("metric", sort=False):
        if level == "cells":
            medians = {c: df.loc[df["condition"] == c, metric].dropna().to_numpy(float)
                       for c in [ref, *rows["condition"]]}
        else:
            medians = {c: np.array([np.median(r) for r in _replicate_arrays(df, c, metric)])
                       for c in [ref, *rows["condition"]]}
        tested = [i for i, c in rows["condition"].items() if len(medians[c]) >= 2]
        if len(medians[ref]) < 2 or not tested:
            continue
        samples = [medians[rows.at[i, "condition"]] for i in tested]
        if np.ptp(np.concatenate(samples + [medians[ref]])) == 0:
            continue  # all medians identical: test undefined
        out = stats.dunnett(*samples, control=medians[ref])
        p.loc[tested] = out.pvalue
    return p


P_ADJUST_NAMES = {
    "holm": "Holm", "bonferroni": "Bonferroni", "fdr_bh": "Benjamini–Hochberg",
    "fdr_by": "Benjamini–Yekutieli", "sidak": "Šidák", "holm-sidak": "Holm–Šidák",
}


def _adjust(p, method):
    """Corrected p-values for a Series of p-values; NaN stays NaN."""
    out = pd.Series(np.nan, index=p.index)
    ok = p.notna()
    if ok.any():
        out[ok] = multipletests(p[ok], method=method)[1]
    return out


def anova_tests(df, metrics, p_adjust="fdr_bh"):
    """One-way ANOVA on cells: does any condition differ? One row per metric.

    Conditions with fewer than 2 values for the metric are left out.
    p_anova_adj: p-values corrected over the metrics with `p_adjust`
    (a statsmodels multipletests method).
    """
    rows = []
    for metric in metrics:
        if metric not in df.columns:
            warnings.warn(f"{metric} not in the data; skipped")
            continue
        groups = [g[metric].dropna().to_numpy(float)
                  for _, g in df.groupby("condition", observed=True)]
        groups = [g for g in groups if len(g) >= 2]
        row = dict(metric=metric, n_conditions=len(groups), n_cells=sum(map(len, groups)),
                   F=np.nan, p_anova=np.nan)
        if len(groups) >= 2 and np.ptp(np.concatenate(groups)) > 0:
            out = stats.f_oneway(*groups)
            row.update(F=out.statistic, p_anova=out.pvalue)
        rows.append(row)
    res = pd.DataFrame(rows)
    res["p_anova_adj"] = _adjust(res["p_anova"], p_adjust)
    return res


def pairwise_mannwhitney(df, metrics, pairs, p_adjust="holm", scope="metric"):
    """Pairwise two-sided Mann-Whitney U tests on cells, with p-value correction.

    One row per metric x pair (condition, baseline).
    U         : Mann-Whitney U of `condition` (n_cells * n_cells_baseline / 2
                means no difference; larger = condition tends to be higher)
    direction : "higher" / "lower" / "equal": condition vs baseline
    p_mw      : raw p-value
    p_adj     : corrected with `p_adjust` (a statsmodels multipletests method:
                "holm", "bonferroni", "fdr_bh", ...) over the comparisons of
                each metric (scope="metric", the usual post-hoc family) or over
                all metrics x comparisons together (scope="all").
    """
    if scope not in ("metric", "all"):
        raise ValueError('scope must be "metric" or "all"')
    rows = []
    for metric in metrics:
        if metric not in df.columns:
            warnings.warn(f"{metric} not in the data; skipped")
            continue
        for a, b in pairs:
            xa = df.loc[df["condition"] == a, metric].dropna().to_numpy(float)
            xb = df.loc[df["condition"] == b, metric].dropna().to_numpy(float)
            row = dict(metric=metric, condition=a, baseline=b,
                       n_cells=len(xa), n_cells_baseline=len(xb),
                       median=np.median(xa) if len(xa) else np.nan,
                       median_baseline=np.median(xb) if len(xb) else np.nan,
                       U=np.nan, direction="", p_mw=np.nan)
            if len(xa) and len(xb) and np.ptp(np.concatenate([xa, xb])) > 0:
                out = stats.mannwhitneyu(xa, xb, alternative="two-sided")
                centre = len(xa) * len(xb) / 2
                row.update(U=out.statistic, p_mw=out.pvalue,
                           direction="higher" if out.statistic > centre
                           else "lower" if out.statistic < centre else "equal")
            rows.append(row)
    res = pd.DataFrame(rows)
    if res.empty:
        return res
    if scope == "all":
        res["p_adj"] = _adjust(res["p_mw"], p_adjust)
    else:
        res["p_adj"] = res.groupby("metric", sort=False)["p_mw"].transform(
            lambda p: _adjust(p, p_adjust))
    res.attrs["caption"] = (f"Mann–Whitney U on cells, {P_ADJUST_NAMES.get(p_adjust, p_adjust)}-"
                            f"corrected {'within each metric' if scope == 'metric' else 'over all tests'}")
    TEST_CAPTIONS["p_adj"] = res.attrs["caption"]
    return res


# ----- Tests on the means of replicates (same method as the DNA fiber project) -----

def replicate_means(df, metric, stat="mean"):
    """Replicate x condition table: the mean (or median) of the cells of each replicate."""
    return (df.dropna(subset=[metric])
              .groupby(["replicate", "condition"], observed=True)[metric]
              .agg(stat).unstack("condition"))


def friedman_tests(df, metrics, stat="mean", p_adjust="fdr_bh", n_resamples=99_999, seed=0):
    """Friedman test on the means of replicates: does ANY condition differ?

    Conditions are ranked inside each replicate, so shifts of a whole replicate
    (day) don't matter. Only replicates that contain every condition are used.
    One row per metric.

    p_friedman     : p-value from permuting the conditions inside the replicates
                     (the chi-square approximation is poor for few replicates)
    p_friedman_adj : corrected over the metrics with `p_adjust`
    Kendall_W      : agreement of the ranking between replicates, from 0 (none)
                     to 1 (same order of conditions in every replicate)
    """
    rows = []
    for metric in metrics:
        if metric not in df.columns:
            warnings.warn(f"{metric} not in the data; skipped")
            continue
        wide = replicate_means(df, metric, stat).reindex(columns=df["condition"].cat.categories)
        wide = wide.dropna()
        n, k = wide.shape
        row = dict(metric=metric, n_conditions=k, n_replicates=n,
                   Chi2=np.nan, Kendall_W=np.nan, p_friedman=np.nan)
        if n >= 2 and k >= 2:
            ranks = stats.rankdata(wide.to_numpy(float), axis=1)
            centre = n * (k + 1) / 2
            # With fixed ranks inside the replicates, the statistic only depends on this sum
            spread = np.sum((ranks.sum(axis=0) - centre) ** 2)
            largest = n * np.sum((ranks - (k + 1) / 2) ** 2)
            if largest > 0:
                rng = np.random.default_rng(seed)
                sums = sum(rng.permuted(np.tile(r, (n_resamples, 1)), axis=1) for r in ranks)
                extreme = np.sum(np.sum((sums - centre) ** 2, axis=1) >= spread - 1e-9)
                row.update(Kendall_W=spread / largest, Chi2=n * (k - 1) * spread / largest,
                           p_friedman=(extreme + 1) / (n_resamples + 1))
        rows.append(row)
    res = pd.DataFrame(rows)
    res["p_friedman_adj"] = _adjust(res["p_friedman"], p_adjust)
    return res


def replicate_tests(df, metrics, reference, stat="mean", correction="dunnett",
                    alpha=0.05, seed=0):
    """Each condition vs `reference` on the means of replicates (n = replicates).

    Model, per metric: log(replicate mean) = condition + replicate. The replicate
    term removes day-to-day shifts that affect all conditions alike (with two
    conditions this is the paired t-test on log means); the log turns
    differences into fold changes. Replicate IDs must therefore mean the same
    experiment in every condition.

    One row per metric x condition:
    mean, mean_baseline : mean of the replicate means
    fold                : condition / reference (geometric mean over replicates)
    ci_low, ci_high     : confidence interval of `fold` (simultaneous for
                          "dunnett", per comparison otherwise)
    p_raw, p_adj        : t-test p-value, and corrected over the conditions of
                          the metric with `correction` ("dunnett", "holm",
                          "fdr_bh", "bonferroni" or None)
    same_direction      : all replicates change in the same direction
    F, p_F              : F-test "does any condition differ" of the same model
    """
    rows = []
    for metric in metrics:
        if metric not in df.columns:
            warnings.warn(f"{metric} not in the data; skipped")
            continue
        wide = replicate_means(df, metric, stat)
        if reference not in wide.columns:
            raise ValueError(f"reference {reference!r} has no values for {metric}")
        others = [c for c in df["condition"].cat.categories if c in wide.columns and c != reference]
        long = wide[[reference, *others]].stack().dropna()
        reps = long.index.get_level_values(0).to_numpy()
        conds = long.index.get_level_values(1).to_numpy()
        k = len(others)
        first = len(rows)
        for c in others:
            ratio = (wide[c] / wide[reference]).dropna()
            up, down = (ratio > 1).all(), (ratio < 1).all()
            rows.append(dict(
                metric=metric, condition=c, baseline=reference,
                n_rep=int(wide[c].notna().sum()), n_rep_baseline=int(wide[reference].notna().sum()),
                n_cells=int(df.loc[df["condition"] == c, metric].notna().sum()),
                n_cells_baseline=int(df.loc[df["condition"] == reference, metric].notna().sum()),
                mean=wide[c].mean(), mean_baseline=wide[reference].mean(),
                fold=np.nan, ci_low=np.nan, ci_high=np.nan, direction="",
                same_direction=bool(len(ratio) and (up or down)),
                t=np.nan, df=np.nan, p_raw=np.nan, p_adj=np.nan, F=np.nan, p_F=np.nan))
        if k == 0:
            continue
        if (long <= 0).any():
            warnings.warn(f"{metric}: a replicate mean is <= 0, no test on the log scale")
            continue

        # Design matrix: intercept, replicates (blocks), conditions vs reference
        y = np.log(long.to_numpy(float))
        block = np.column_stack([np.ones(len(y))] +
                                [(reps == r).astype(float) for r in pd.unique(reps)[1:]])
        X = np.hstack([block, np.column_stack([(conds == c).astype(float) for c in others])])
        if np.linalg.matrix_rank(X) < X.shape[1]:
            raise ValueError(f"{metric}: some conditions share no replicate with the reference; "
                             "use the same replicate IDs across conditions")
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        effect = beta[-k:]
        dof = len(y) - X.shape[1]
        rss = float(np.sum((y - X @ beta) ** 2))
        se = t = p = p_adj = crit = np.full(k, np.nan)
        F = p_F = np.nan
        if dof >= 1 and rss > 1e-20:
            cov = np.linalg.inv(X.T @ X)[-k:, -k:]
            se = np.sqrt(rss / dof * np.diag(cov))
            t = effect / se
            p = 2 * stats.t.sf(np.abs(t), dof)
            rss0 = float(np.sum((y - block @ np.linalg.lstsq(block, y, rcond=None)[0]) ** 2))
            F = (rss0 - rss) / k / (rss / dof)
            p_F = float(stats.f.sf(F, k, dof))
            crit = stats.t.ppf(1 - alpha / 2, dof)
            if correction == "dunnett" and k > 1:
                # max |t| over the comparisons, which are correlated through the reference
                corr = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
                mvt = stats.multivariate_t(shape=corr, df=dof, seed=seed)
                p_adj = np.array([
                    1 - mvt.cdf(np.full(k, abs(v)), lower_limit=np.full(k, -abs(v)),
                                maxpts=200_000, random_state=np.random.default_rng(seed))
                    for v in t])
                p_adj = np.clip(p_adj, p, 1)
                crit = np.quantile(np.abs(mvt.rvs(400_000, random_state=seed)).max(axis=1), 1 - alpha)
            elif correction in ("dunnett", None):
                p_adj = p
            else:
                p_adj = multipletests(p, method=correction)[1]
        low, high = np.exp(effect - crit * se), np.exp(effect + crit * se)
        for i in range(k):
            rows[first + i].update(
                fold=np.exp(effect[i]), ci_low=low[i], ci_high=high[i],
                direction="higher" if effect[i] > 0 else "lower" if effect[i] < 0 else "equal",
                t=t[i], df=dof, p_raw=p[i], p_adj=p_adj[i], F=F, p_F=p_F)
    name = {"dunnett": "Dunnett-corrected", None: "uncorrected"}.get(
        correction, f"{P_ADJUST_NAMES.get(correction, correction)}-corrected")
    TEST_CAPTIONS["p_adj"] = f"each condition vs {reference} on replicate {stat}s, {name}"
    return pd.DataFrame(rows)


def replicate_consistency(df, metrics, reference):
    """Cliff's delta vs the reference inside every replicate (descriptive).

    The stars are Mann-Whitney tests on the cells of that replicate,
    Holm-corrected over its conditions. They mean "different in this
    experiment", not "reproducible".
    """
    rows = []
    others = [c for c in df["condition"].cat.categories if c != reference]
    for metric in metrics:
        for rep, sub in df.groupby("replicate"):
            ref = sub.loc[sub["condition"] == reference, metric].dropna()
            part = []
            for c in others:
                x = sub.loc[sub["condition"] == c, metric].dropna()
                ok = len(x) and len(ref)
                part.append(dict(metric=metric, condition=c, replicate=f"rep {rep}",
                                 cliffs_delta=cliffs_delta(x, ref),
                                 p_mw=stats.mannwhitneyu(x, ref).pvalue if ok else np.nan))
            part = pd.DataFrame(part)
            part["p_adj"] = _adjust(part["p_mw"], "holm")
            rows.append(part)
    res = pd.concat(rows, ignore_index=True)
    res["text"] = [f"{d:+.2f} {stars(p)}" if pd.notna(d) else ""
                   for d, p in zip(res["cliffs_delta"], res["p_adj"])]
    wide = res.pivot(index=["metric", "condition"], columns="replicate", values="text")
    order = pd.MultiIndex.from_product([metrics, others], names=["metric", "condition"])
    return res.drop(columns="text"), wide.reindex(order)


def plot_significance_heatmap(results, p_col="p_adj", metrics=None, names=None):
    """Metric x comparison grid of pairwise_mannwhitney results.

    Colour = direction x -log10(corrected p): red = condition higher than its
    baseline, blue = lower, white = no evidence of a difference. Stars from
    the corrected p-value.
    """
    res = results.copy()
    res["comparison"] = res["condition"].astype(str) + " vs " + res["baseline"].astype(str)
    order = [m for m in (metrics or list(dict.fromkeys(res["metric"]))) if m in set(res["metric"])]
    cols = list(dict.fromkeys(res["comparison"]))
    sign = res["direction"].map({"higher": 1, "lower": -1}).fillna(0)
    res["score"] = sign * -np.log10(res[p_col].clip(lower=1e-300))
    score = res.pivot(index="metric", columns="comparison", values="score").reindex(index=order, columns=cols)
    p = res.pivot(index="metric", columns="comparison", values=p_col).reindex(index=order, columns=cols)
    vmax = 4  # colour saturates at p = 1e-4

    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, ax = plt.subplots(figsize=(2.6 + 1.25 * score.shape[1], 0.5 * len(order) + 1.6))
        sns.heatmap(score.clip(-vmax, vmax), cmap="RdBu_r", vmin=-vmax, vmax=vmax, center=0,
                    linewidths=1.5, linecolor="white", ax=ax,
                    cbar_kws={"label": "direction × −log10(p adj)", "shrink": 0.8})
        for r, metric in enumerate(order):
            for c, comp in enumerate(cols):
                s = stars(p.loc[metric, comp])
                if not s:
                    continue
                d = score.loc[metric, comp]
                ink = "white" if abs(d) > 0.6 * vmax else "#111111"
                sig = s != "ns"
                ax.text(c + 0.5, r + 0.5, s, ha="center", va="center", color=ink,
                        **({"fontsize": 13, "fontweight": "bold"} if sig
                           else {"fontsize": 8, "style": "italic", "alpha": 0.6}))
        ax.set_yticklabels([pretty(m, names) for m in order], rotation=0)
        ax.set_xticklabels(cols, rotation=45, ha="right", rotation_mode="anchor")
        ax.tick_params(length=0)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title(f"Pairwise comparisons  ·  {test_caption(p_col)}", pad=10)
        fig.tight_layout()
    return fig


TEST_CAPTIONS = {
    "q_replicates": "Welch t-test on replicate medians, BH-corrected",
    "q_cells": "Mann–Whitney U on cells, BH-corrected (descriptive)",
    "q_dunnett": "Dunnett's test vs reference on replicate medians, BH over metrics",
    "q_dunnett_cells": "Dunnett's test vs reference on cells, BH over metrics (descriptive)",
    "p_adj": "Mann–Whitney U on cells, corrected p-values",
}


def test_caption(q_col):
    """One-line description of the test behind a q-value column."""
    return TEST_CAPTIONS.get(q_col, q_col)


def stars(q):
    """Significance stars for a q-value."""
    if pd.isna(q):
        return ""
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "ns"


# =====================================================
# 4. PLOTS
# =====================================================

# Names shown on the plots instead of the column names
DISPLAY_NAMES = {
    "n_foci": "Foci per cell",
    "foci_density": "Foci density",
    "area_fraction": "Area fraction",
    "fraction_signal_in_foci": "Signal in foci",
    "partition_coefficient": "Partition coefficient",
    "area": "Focus area",
    "equivalent_diameter_area": "Focus diameter",
    "eccentricity": "Eccentricity",
    "solidity": "Solidity",
    "perimeter": "Focus perimeter",
    "size_gini": "Size inequality (Gini)",
    "clark_evans_ratio": "Clark–Evans ratio",
    "nn_distance": "Nearest-focus distance",
    "nn_gap": "Gap to nearest focus",
    "fraction_touching": "Touching foci",
    "mean_intensity": "Focus mean intensity",
    "max_intensity": "Focus max intensity",
    "min_intensity": "Focus min intensity",
    "nucleus_mean_intensity": "Nuclear intensity",
    "nucleoplasm_mean_intensity": "Nucleoplasm intensity",
}


def pretty(metric, names=None):
    """Display name of a metric: `names`, then DISPLAY_NAMES, then the column
    name with underscores replaced by spaces."""
    names = names or {}
    return names.get(metric) or DISPLAY_NAMES.get(metric) or metric.replace("_", " ").capitalize()


STYLE = {
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "axes.labelcolor": "#333333",
    "axes.edgecolor": "#555555",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "xtick.labelsize": 9,
    "ytick.labelsize": 8,
    "xtick.color": "#333333",
    "ytick.color": "#555555",
    "legend.fontsize": 9,
    "figure.facecolor": "white",
}

STAR_STYLE = dict(fontsize=15, fontweight="bold", color="#111111")
NS_STYLE = dict(fontsize=9, style="italic", color="#888888")


BRACKET_IN = 0.27      # height of one bracket level, in inches


def _bracket_items(comparisons, conditions, q_col, show_ns):
    """(x positions, stars) of the brackets to draw for one metric."""
    items = []
    for _, r in comparisons.iterrows():
        if r["condition"] not in conditions or r["baseline"] not in conditions:
            continue
        s = stars(r[q_col])
        if not s or (s == "ns" and not show_ns):
            continue
        items.append(((conditions.index(r["baseline"]), conditions.index(r["condition"])), s))
    return items


def _bracket_levels(pairs):
    """Stack comparison brackets: short spans low, no overlap on a level.
    `pairs` = list of (i, j) x positions; returns a level per pair."""
    order = sorted(range(len(pairs)), key=lambda k: (abs(pairs[k][1] - pairs[k][0]), min(pairs[k])))
    taken, levels = {}, [0] * len(pairs)
    for k in order:
        lo, hi = sorted(pairs[k])
        lvl = 0
        while any(lo < b and a < hi for a, b in taken.get(lvl, [])):
            lvl += 1
        taken.setdefault(lvl, []).append((lo, hi))
        levels[k] = lvl
    return levels


def _draw_brackets(ax, items, log):
    """Raise the y axis to make room, then draw the brackets with their stars."""
    from matplotlib import transforms
    fig_h_in = ax.get_position().height * ax.figure.get_figheight()
    step = BRACKET_IN / fig_h_in                      # one level, in axes fraction
    levels = _bracket_levels([p for p, _ in items]) if items else []
    n_lev = (max(levels) + 1) if levels else 0
    data_frac = max(0.35, 1 - 0.04 - step * max(n_lev, 0.6) - 0.02)
    lo, hi = ax.get_ylim()
    if log:
        llo, lhi = np.log10(lo), np.log10(hi)
        ax.set_ylim(lo, 10 ** (llo + (lhi - llo) / data_frac))
    else:
        ax.set_ylim(lo, lo + (hi - lo) / data_frac)
    trans = transforms.blended_transform_factory(ax.transData, ax.transAxes)
    y0 = data_frac + 0.03
    tick = min(0.022, step * 0.25)
    for ((i, j), s), lvl in zip(items, levels):
        a, b = sorted((i, j))
        y = y0 + lvl * step
        sig = s != "ns"
        colour = "#222222" if sig else "#b3b3b3"
        ax.plot([a + 0.06, a + 0.06, b - 0.06, b - 0.06], [y - tick, y, y, y - tick],
                transform=trans, color=colour, linewidth=1.1 if sig else 0.8,
                clip_on=False, zorder=5, solid_capstyle="butt")
        ax.text((a + b) / 2, y + (0.002 if sig else 0.006), s, transform=trans,
                ha="center", va="center_baseline" if sig else "bottom", clip_on=False, zorder=6,
                **({**STAR_STYLE, "fontsize": 13} if sig else {**NS_STYLE, "fontsize": 8}))


def plot_superplots(df, metrics, labels=None, log_metrics=(), ncols=4,
                    height=3.4, results=None, q_col="q_replicates", title=None,
                    names=None, show_ns="auto", stat="median"):
    """SuperPlot grid: one panel per metric.

    grey shape : distribution of all cells of the condition (violin)
    small dots : cells, coloured by replicate (by condition if one replicate)
    big dots   : replicate medians, or means with stat="mean" (black edge)
    black bar  : mean of the big dots; error bar = SD between replicates
    brackets   : one bracket per comparison in `results` (condition vs its
                 baseline), stacked above the data, with the q-value as stars:
                 * < 0.05, ** < 0.01, *** < 0.001; ns in grey (hidden with
                 show_ns=False; "auto" = shown when a panel has at most 3
                 comparisons)
    title      : figure title, shown above the legend
    names      : {metric: panel title}, overrides DISPLAY_NAMES
    labels     : {metric: y-axis label (unit)}
    """
    labels = labels or {}
    metrics = [m for m in metrics if m in df.columns]
    conditions = list(df["condition"].cat.categories)
    replicates = sorted(df["replicate"].unique(), key=str)
    one_rep = len(replicates) == 1
    if one_rep:  # colour by condition: a single replicate colour tells nothing
        cond_palette = dict(zip(conditions, sns.color_palette("colorblind", len(conditions))))
    else:
        rep_palette = dict(zip(replicates, sns.color_palette("colorblind", len(replicates))))
    colour = (lambda cond, rep: cond_palette[cond]) if one_rep else (lambda cond, rep: rep_palette[rep])

    rotate = max(len(str(c)) for c in conditions) > 6 or len(conditions) > 4
    ncols = min(ncols, len(metrics))
    nrows = int(np.ceil(len(metrics) / ncols))

    # Brackets per metric; panels grow with the number of bracket levels
    brackets, max_levels = {}, 0
    if results is not None:
        for metric in metrics:
            comp = results[results["metric"] == metric]
            ns_on = (len(comp) <= 3) if show_ns == "auto" else bool(show_ns)
            items = _bracket_items(comp, conditions, q_col, ns_on)
            brackets[metric] = items
            if items:
                max_levels = max(max_levels, max(_bracket_levels([p for p, _ in items])) + 1)
        height = height + BRACKET_IN * max_levels
    rng = np.random.default_rng(0)

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                                 figsize=(ncols * (1.0 + 0.75 * len(conditions)), nrows * height))

        for ax, metric in zip(axes.flat, metrics):
            log = metric in log_metrics and (df[metric].dropna() > 0).all()
            for i, cond in enumerate(conditions):
                sub = df[(df["condition"] == cond) & df[metric].notna()]
                if sub.empty:
                    continue
                all_vals = sub[metric].to_numpy(float)
                if len(all_vals) >= 3 and np.ptp(all_vals) > 0:
                    vdata = np.log10(all_vals) if log else all_vals
                    parts = ax.violinplot(vdata, positions=[i], widths=0.8, showextrema=False)
                    for body in parts["bodies"]:
                        if log:  # violin computed in log space, drawn on the log axis
                            path = body.get_paths()[0]
                            path.vertices[:, 1] = 10 ** path.vertices[:, 1]
                        body.set_facecolor("#ececec")
                        body.set_edgecolor("none")
                        body.set_alpha(1)
                        body.set_zorder(0)

                reps = sorted(sub["replicate"].unique(), key=str)
                offsets = np.linspace(-0.18, 0.18, len(reps)) if len(reps) > 1 else [0.0]
                rep_medians = []
                for off, rep in zip(offsets, reps):
                    vals = sub.loc[sub["replicate"] == rep, metric].to_numpy(float)
                    c = colour(cond, rep)
                    ax.scatter(i + off + rng.uniform(-0.09, 0.09, len(vals)), vals, s=9,
                               color=c, alpha=0.45, linewidths=0, zorder=1)
                    med = np.mean(vals) if stat == "mean" else np.median(vals)
                    rep_medians.append(med)
                    ax.scatter(i + off, med, s=70, color=c, edgecolor="black",
                               linewidths=1, zorder=4)
                m = np.mean(rep_medians)
                ax.hlines(m, i - 0.3, i + 0.3, color="black", linewidth=2.2, zorder=3)
                if len(rep_medians) > 1:
                    ax.errorbar(i, m, yerr=np.std(rep_medians, ddof=1), color="black",
                                capsize=4, capthick=1.2, linewidth=1.2, zorder=3)

            # y range from the data (the log-space violins would distort autoscaling)
            finite = df[metric].dropna().to_numpy(float)
            if len(finite):
                lo, hi = finite.min(), finite.max()
                if log:
                    llo, lhi = np.log10(lo), np.log10(hi)
                    pad = 0.06 * (lhi - llo or 1)
                    ax.set_ylim(10 ** (llo - pad), 10 ** (lhi + pad))
                else:
                    pad = 0.06 * (hi - lo or abs(hi) or 1)
                    ax.set_ylim(lo - pad, hi + pad)
            if log:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_formatter(plt.NullFormatter())
            ax.set_xticks(range(len(conditions)))
            ax.set_xticklabels(conditions, rotation=30 if rotate else 0,
                               ha="right" if rotate else "center")
            ax.set_xlim(-0.6, len(conditions) - 0.4)
            ax.tick_params(axis="x", length=0)
            ax.set_title(pretty(metric, names), pad=10)
            ax.set_ylabel(labels.get(metric, ""))
            sns.despine(ax=ax)

            if results is not None:
                brackets_to_draw = (ax, brackets.get(metric, []), log)
                ax._brackets = brackets_to_draw

        for ax in list(axes.flat)[len(metrics):]:
            ax.axis("off")

        if one_rep:
            handles = []
        else:
            handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=8, color=c,
                                  markeredgecolor="black", label=f"Replicate {r}")
                       for r, c in rep_palette.items()]
        # Fixed band (inches) at the top for the title and the legend
        fig_h = fig.get_figheight()
        title_h = 0.3 if title else 0.0
        band = title_h + (0.22 if handles else 0.0)
        if title:
            # fig.text, not suptitle: tight_layout would reserve space for a suptitle twice
            fig.text(0.5, 1 - 0.06 / fig_h, title, ha="center", va="top",
                     fontsize=14, fontweight="bold")
        if handles:
            fig.legend(handles=handles, loc="upper center", ncol=min(len(handles), 8),
                       bbox_to_anchor=(0.5, 1 - (title_h - 0.02) / fig_h), frameon=False,
                       handletextpad=0.3, columnspacing=1.2, borderaxespad=0)
        foot = 0.3 if results is not None else 0.0
        fig.tight_layout(rect=(0, foot / fig_h, 1, 1 - band / fig_h), w_pad=1.5, h_pad=1.5)
        for ax in axes.flat:
            if hasattr(ax, "_brackets"):
                _draw_brackets(*ax._brackets)
        if results is not None:
            sym = "p adj" if q_col == "p_adj" else "q"
            fig.text(0.5, 0.04 / fig_h, f"* {sym} < 0.05, ** {sym} < 0.01, *** {sym} < 0.001  ·  {test_caption(q_col)}",
                     ha="center", va="bottom", fontsize=8, color="#555555")
    return fig


def plot_fold_changes(df, results, metrics, stat="mean", ncols=4, names=None):
    """Fold change vs the reference: one panel per metric, one row per condition.

    coloured dots  : ratio condition / reference inside each replicate
    black dot, line: mean fold change and its confidence interval, from
                     `replicate_tests`; a line that doesn't cross 1 is significant
    number         : p_adj
    """
    metrics = [m for m in metrics if m in set(results["metric"])]
    reference = results["baseline"].iloc[0]
    replicates = sorted(df["replicate"].unique(), key=str)
    palette = dict(zip(replicates, sns.color_palette("colorblind", len(replicates))))
    ncols = min(ncols, len(metrics))
    nrows = int(np.ceil(len(metrics) / ncols))
    n_cond = results["condition"].nunique()
    with plt.rc_context({**STYLE, "axes.grid.axis": "x"}):
        fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                                 figsize=(3.9 * ncols, nrows * (1.1 + 0.42 * n_cond) + 0.3))
        for ax, metric in zip(axes.flat, metrics):
            res = results[results["metric"] == metric].reset_index(drop=True)
            wide = replicate_means(df, metric, stat)
            ax.axvline(1, color="#777777", linewidth=1, linestyle=(0, (4, 3)), zorder=1)
            for y, r in res.iterrows():
                ratio = wide[r["condition"]] / wide[reference]
                for j, rep in enumerate(replicates):
                    if rep in ratio.index:
                        ax.scatter(ratio[rep], y + 0.22 + 0.07 * (j - (len(replicates) - 1) / 2),
                                   s=26, color=palette[rep], linewidths=0, zorder=2)
                ax.plot([r["ci_low"], r["ci_high"]], [y, y], color="#111111", linewidth=1.5, zorder=3)
                ax.scatter(r["fold"], y, s=36, color="#111111", zorder=4)
                if pd.notna(r["p_adj"]):
                    sig = r["p_adj"] < 0.05
                    ax.text(1.02, y, "<0.001" if r["p_adj"] < 0.001 else ">0.99" if r["p_adj"] > 0.99
                            else f"{r['p_adj']:.2g}",
                            transform=ax.get_yaxis_transform(), va="center", fontsize=8,
                            fontweight="bold" if sig else "normal",
                            color="#111111" if sig else "#888888")
            ax.text(1.02, -0.75, "p adj", transform=ax.get_yaxis_transform(), va="center",
                    fontsize=8, color="#333333")
            ax.set_xscale("log")
            ax.autoscale_view()
            lo, hi = ax.get_xlim()
            ticks = (2.0 ** np.arange(-8, 9) if hi / lo > 8
                     else np.array([0.25, 0.35, 0.5, 0.7, 1, 1.5, 2, 3, 4]) if hi / lo > 2.2
                     else np.arange(0.2, 3.01, 0.2 if hi - lo > 0.5 else 0.1 if hi - lo > 0.2 else 0.05))
            ax.set_xticks([v for v in ticks if lo <= v <= hi])
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.3g}"))
            ax.xaxis.set_minor_locator(plt.NullLocator())
            ax.set_xlim(lo, hi)
            ax.set_yticks(range(len(res)), res["condition"])
            ax.set_ylim(len(res) - 0.4, -0.6)
            ax.tick_params(axis="y", length=0)
            ax.set_title(pretty(metric, names), pad=12)
            ax.set_xlabel(f"fold change vs {reference}")
            sns.despine(ax=ax, left=True)
        for ax in list(axes.flat)[len(metrics):]:
            ax.axis("off")
        handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=6, color=c, label=f"Replicate {r}")
                   for r, c in palette.items()]
        handles.append(plt.Line2D([], [], marker="o", color="#111111", markersize=6, label="mean, 95 % CI"))
        h = fig.get_figheight()
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
                   bbox_to_anchor=(0.5, 1))
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / h), w_pad=2, h_pad=1.5)
    return fig


def plot_replicate_heatmap(per_replicate, metrics=None, names=None):
    """Heatmap of `replicate_consistency`: is the effect seen in every replicate?

    One block per condition, one column per replicate, one row per metric.
    Colour = Cliff's delta vs the reference inside that replicate (red = higher,
    blue = lower). Number = Mann-Whitney p-value on the cells of that replicate,
    Holm-corrected over its conditions; bold with stars if < 0.05.
    Descriptive: an effect is reproducible only if a block has one colour.
    """
    res = per_replicate
    order = [m for m in (metrics or pd.unique(res["metric"])) if m in set(res["metric"])]
    conditions = list(pd.unique(res["condition"]))
    reps = sorted(res["replicate"].unique())
    vmax = 0.6  # |delta| > 0.47 is a large effect
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, axes = plt.subplots(
            1, len(conditions) + 1, squeeze=False, layout="constrained",
            figsize=(2.8 + 0.68 * len(reps) * len(conditions), 0.46 * len(order) + 1.7),
            width_ratios=[len(reps)] * len(conditions) + [0.25])
        cax = axes[0, -1]
        for k, (ax, cond) in enumerate(zip(axes[0], conditions)):
            sub = res[res["condition"] == cond]
            delta = sub.pivot(index="metric", columns="replicate", values="cliffs_delta").reindex(index=order, columns=reps)
            p = sub.pivot(index="metric", columns="replicate", values="p_adj").reindex(index=order, columns=reps)
            sns.heatmap(delta, cmap="RdBu_r", vmin=-vmax, vmax=vmax, center=0, linewidths=1.5,
                        linecolor="white", ax=ax, cbar=k == 0, cbar_ax=cax if k == 0 else None,
                        cbar_kws={"label": "Cliff's delta vs reference", "extend": "both"} if k == 0 else None)
            for r, metric in enumerate(order):
                for c, rep in enumerate(reps):
                    q = p.loc[metric, rep]
                    if pd.isna(q):
                        continue
                    sig = q < 0.05
                    text = "<0.001" if q < 0.001 else f"{q:.3f}" if q < 0.1 else f"{q:.2f}"
                    ink = "white" if abs(delta.loc[metric, rep]) > 0.6 * vmax else "#111111"
                    ax.text(c + 0.5, r + 0.5, f"{text}\n{stars(q)}" if sig else text,
                            ha="center", va="center", color=ink, linespacing=0.95,
                            fontsize=8.5 if sig else 8, fontweight="bold" if sig else "normal")
            ax.set_title(str(cond), pad=8)
            ax.set_xticklabels(reps, rotation=0)
            ax.set_yticks(np.arange(len(order)) + 0.5 if k == 0 else [])
            if k == 0:
                ax.set_yticklabels([pretty(m, names) for m in order], rotation=0)
            ax.tick_params(length=0)
            ax.set_xlabel("")
            ax.set_ylabel("")
        fig.suptitle("Each replicate separately  ·  numbers: p adj, Mann–Whitney U on cells of one replicate, "
                     "Holm-corrected over the conditions (descriptive)  ·  * < 0.05, ** < 0.01, *** < 0.001",
                     fontsize=9, color="#555555")
    return fig


# =====================================================
# 5. EXPRESSION LEVEL
# =====================================================

def expression_correlation(df, metrics, expr_col="nucleus_mean_intensity"):
    """Spearman rho of each metric with expression level, per condition."""
    rows = []
    for metric in metrics:
        if metric not in df.columns or metric == expr_col:
            continue
        row = dict(metric=metric)
        for cond, g in df.groupby("condition", observed=True):
            g = g[[metric, expr_col]].dropna()
            row[str(cond)] = stats.spearmanr(g[metric], g[expr_col]).statistic if len(g) >= 5 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("metric").round(2)
