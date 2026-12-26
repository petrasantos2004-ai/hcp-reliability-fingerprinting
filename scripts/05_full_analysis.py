from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================================
# CONFIGURATION
# ==========================================================
# Set HCP_TEST_DIR and HCP_RETEST_DIR, or use the default folders.
RESULTS_DIR = Path(os.environ.get("HCP_TEST_DIR", "results"))
RESULTS_R_DIR = Path(os.environ.get("HCP_RETEST_DIR", "results_r"))
OUT_DIR = Path("hcp_fingerprinting_outputs")
OUT_DIR.mkdir(exist_ok=True, parents=True)

RUNS = [
    "rfMRI_REST1_LR",
    "rfMRI_REST1_RL",
    "rfMRI_REST2_LR",
    "rfMRI_REST2_RL",
]

# If True, subjects missing any file needed for a run are skipped for that run.
STRICT_FILE_CHECKS = True

# QC thresholds (you can change these later)
MAX_MEAN_RELATIVE_RMS = None   # e.g. 0.2 if you want to exclude high-motion subjects
MAX_MEAN_ABSOLUTE_RMS = None   # optional

# Thresholds for ICC feature selection.
ICC_PERCENTILES = [50, 60, 70, 75, 80, 85, 90, 95]

# Random seed for any future extensions
SEED = 42
np.random.seed(SEED)


# ==========================================================
# UTILS
# ==========================================================
def safe_corr_1d(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation between two 1D arrays with zero-variance protection."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    da = np.linalg.norm(a)
    db = np.linalg.norm(b)
    if da == 0 or db == 0:
        return 0.0
    return float(np.dot(a, b) / (da * db))


def corr_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Row-wise Pearson correlation matrix.
    A shape: (n_samples_A, n_features)
    B shape: (n_samples_B, n_features)
    Returns shape: (n_samples_A, n_samples_B)
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)

    A = A - A.mean(axis=1, keepdims=True)
    B = B - B.mean(axis=1, keepdims=True)

    A_norm = np.linalg.norm(A, axis=1, keepdims=True)
    B_norm = np.linalg.norm(B, axis=1, keepdims=True)

    A_norm[A_norm == 0] = 1.0
    B_norm[B_norm == 0] = 1.0

    A = A / A_norm
    B = B / B_norm

    return A @ B.T


def fingerprint_accuracy(A: np.ndarray, B: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Nearest-neighbor identification from A to B.
    Returns accuracy, similarity matrix, predicted match indices.
    """
    S = corr_matrix(A, B)
    pred = np.argmax(S, axis=1)
    truth = np.arange(S.shape[0])
    acc = float(np.mean(pred == truth))
    return acc, S, pred


def identifiability_metrics(S: np.ndarray) -> Dict[str, float]:
    diag = np.diag(S)
    off = S[~np.eye(S.shape[0], dtype=bool)]
    return {
        "I_self": float(np.mean(diag)),
        "I_others": float(np.mean(off)),
        "I_diff": float(np.mean(diag) - np.mean(off)),
    }


def compute_icc_paper(X: np.ndarray) -> float:
    """
    ICC following the variance-decomposition form used in the brain fingerprinting paper:

        ICC = (var_between - var_within / NR) / (var_between + var_within)

    where NR is the number of repeated measures.

    X shape: (n_subjects, n_repeats)
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("X must have shape (n_subjects, n_repeats)")

    n_subjects, n_repeats = X.shape
    if n_subjects < 2 or n_repeats < 2:
        return np.nan

    subj_means = X.mean(axis=1, keepdims=True)
    grand_mean = X.mean()

    # Between-subject variance (mean-square style)
    var_between = np.sum((subj_means - grand_mean) ** 2) / (n_subjects - 1)

    # Within-subject variance
    var_within = np.sum((X - subj_means) ** 2) / (n_subjects * (n_repeats - 1))

    denom = var_between + var_within
    if denom == 0:
        return np.nan

    icc = (var_between - var_within / n_repeats) / denom
    return float(icc)


def percentile_mask(values: np.ndarray, percentile: float) -> np.ndarray:
    thr = np.percentile(values, percentile)
    return values >= thr


def mean_txt_value(path: Path) -> float:
    txt = path.read_text().strip().split()
    if len(txt) == 0:
        return np.nan
    return float(txt[0])


# ==========================================================
# FILE STRUCTURE HELPERS
# ==========================================================
def canonical_subject_id(folder_name: str) -> str:
    """
    Examples:
      100000_Rest3TRecommended   -> 100000
      103818r_Rest3TRecommended  -> 100000
    """
    subject = folder_name.split("_")[0]
    if subject.endswith("r"):
        subject = subject[:-1]
    return subject


def subject_outer_folder(subject_id: str, retest: bool) -> str:
    return f"{subject_id}r_Rest3TRecommended" if retest else f"{subject_id}_Rest3TRecommended"


def get_subject_root(base_dir: Path, subject_id: str, retest: bool) -> Path:
    outer = subject_outer_folder(subject_id, retest=retest)
    return base_dir / outer / subject_id / "MNINonLinear" / "Results"


def get_run_dir(base_dir: Path, subject_id: str, run: str, retest: bool) -> Path:
    return get_subject_root(base_dir, subject_id, retest=retest) / run


def get_edges_path(base_dir: Path, subject_id: str, run: str, retest: bool) -> Path:
    return get_run_dir(base_dir, subject_id, run, retest=retest) / f"{run}_edges_z.npy"


def get_nodal_path(base_dir: Path, subject_id: str, run: str, retest: bool) -> Path:
    return get_run_dir(base_dir, subject_id, run, retest=retest) / f"{run}_nodal_strength_z.npy"


def get_motion_mean_path(base_dir: Path, subject_id: str, run: str, retest: bool, relative: bool = True) -> Path:
    fname = "Movement_RelativeRMS_mean.txt" if relative else "Movement_AbsoluteRMS_mean.txt"
    return get_run_dir(base_dir, subject_id, run, retest=retest) / fname


def discover_subject_ids(results_dir: Path, results_r_dir: Path) -> List[str]:
    test_ids = {canonical_subject_id(p.name) for p in results_dir.iterdir() if p.is_dir()}
    retest_ids = {canonical_subject_id(p.name) for p in results_r_dir.iterdir() if p.is_dir()}
    common = sorted(test_ids.intersection(retest_ids))
    return common


# ==========================================================
# DATA LOADING
# ==========================================================
@dataclass
class SubjectRunData:
    subject_id: str
    run: str
    edges_test: np.ndarray
    edges_retest: np.ndarray
    nodal_test: np.ndarray
    nodal_retest: np.ndarray
    mean_rel_rms_test: Optional[float]
    mean_rel_rms_retest: Optional[float]
    mean_abs_rms_test: Optional[float]
    mean_abs_rms_retest: Optional[float]


class HCPFingerprintDataset:
    def __init__(self, results_dir: Path, results_r_dir: Path, runs: List[str]) -> None:
        self.results_dir = Path(results_dir)
        self.results_r_dir = Path(results_r_dir)
        self.runs = list(runs)
        self.subject_ids = discover_subject_ids(self.results_dir, self.results_r_dir)
        if len(self.subject_ids) == 0:
            raise RuntimeError("No overlapping subject IDs found between test and retest folders.")

    def file_exists_for_run(self, subject_id: str, run: str) -> bool:
        required = [
            get_edges_path(self.results_dir, subject_id, run, retest=False),
            get_edges_path(self.results_r_dir, subject_id, run, retest=True),
            get_nodal_path(self.results_dir, subject_id, run, retest=False),
            get_nodal_path(self.results_r_dir, subject_id, run, retest=True),
        ]
        return all(p.exists() for p in required)

    def load_run(self, run: str) -> List[SubjectRunData]:
        rows: List[SubjectRunData] = []
        skipped = []

        for subject_id in self.subject_ids:
            edges_test_p = get_edges_path(self.results_dir, subject_id, run, retest=False)
            edges_retest_p = get_edges_path(self.results_r_dir, subject_id, run, retest=True)
            nodal_test_p = get_nodal_path(self.results_dir, subject_id, run, retest=False)
            nodal_retest_p = get_nodal_path(self.results_r_dir, subject_id, run, retest=True)

            needed = [edges_test_p, edges_retest_p, nodal_test_p, nodal_retest_p]
            if not all(p.exists() for p in needed):
                skipped.append(subject_id)
                if STRICT_FILE_CHECKS:
                    continue
                else:
                    continue

            edges_test = np.load(edges_test_p)
            edges_retest = np.load(edges_retest_p)
            nodal_test = np.load(nodal_test_p)
            nodal_retest = np.load(nodal_retest_p)

            rel_test_p = get_motion_mean_path(self.results_dir, subject_id, run, retest=False, relative=True)
            rel_retest_p = get_motion_mean_path(self.results_r_dir, subject_id, run, retest=True, relative=True)
            abs_test_p = get_motion_mean_path(self.results_dir, subject_id, run, retest=False, relative=False)
            abs_retest_p = get_motion_mean_path(self.results_r_dir, subject_id, run, retest=True, relative=False)

            rel_test = mean_txt_value(rel_test_p) if rel_test_p.exists() else np.nan
            rel_retest = mean_txt_value(rel_retest_p) if rel_retest_p.exists() else np.nan
            abs_test = mean_txt_value(abs_test_p) if abs_test_p.exists() else np.nan
            abs_retest = mean_txt_value(abs_retest_p) if abs_retest_p.exists() else np.nan

            rows.append(
                SubjectRunData(
                    subject_id=subject_id,
                    run=run,
                    edges_test=edges_test,
                    edges_retest=edges_retest,
                    nodal_test=nodal_test,
                    nodal_retest=nodal_retest,
                    mean_rel_rms_test=rel_test,
                    mean_rel_rms_retest=rel_retest,
                    mean_abs_rms_test=abs_test,
                    mean_abs_rms_retest=abs_retest,
                )
            )

        if len(rows) == 0:
            raise RuntimeError(f"No usable subjects found for run {run}.")

        if skipped:
            print(f"[{run}] skipped {len(skipped)} subjects with missing files.")

        return rows


# ==========================================================
# OPTIONAL QC FILTERING
# ==========================================================
def qc_filter_rows(rows: List[SubjectRunData]) -> List[SubjectRunData]:
    keep = []
    for row in rows:
        ok = True
        if MAX_MEAN_RELATIVE_RMS is not None:
            vals = [row.mean_rel_rms_test, row.mean_rel_rms_retest]
            vals = [v for v in vals if pd.notna(v)]
            if len(vals) > 0 and max(vals) > MAX_MEAN_RELATIVE_RMS:
                ok = False

        if MAX_MEAN_ABSOLUTE_RMS is not None:
            vals = [row.mean_abs_rms_test, row.mean_abs_rms_retest]
            vals = [v for v in vals if pd.notna(v)]
            if len(vals) > 0 and max(vals) > MAX_MEAN_ABSOLUTE_RMS:
                ok = False

        if ok:
            keep.append(row)
    return keep


# ==========================================================
# CORE ANALYSIS FOR ONE RUN
# ==========================================================
def stack_run_arrays(rows: List[SubjectRunData]) -> Dict[str, np.ndarray]:
    subjects = [r.subject_id for r in rows]
    edges_test = np.stack([r.edges_test for r in rows], axis=0)
    edges_retest = np.stack([r.edges_retest for r in rows], axis=0)
    nodal_test = np.stack([r.nodal_test for r in rows], axis=0)
    nodal_retest = np.stack([r.nodal_retest for r in rows], axis=0)

    return {
        "subjects": np.array(subjects),
        "edges_test": edges_test,
        "edges_retest": edges_retest,
        "nodal_test": nodal_test,
        "nodal_retest": nodal_retest,
    }


def run_descriptive_checks(run: str, arrays: Dict[str, np.ndarray]) -> pd.DataFrame:
    desc = pd.DataFrame([
        {
            "run": run,
            "n_subjects": arrays["edges_test"].shape[0],
            "n_edges": arrays["edges_test"].shape[1],
            "n_nodes": arrays["nodal_test"].shape[1],
            "edges_test_nans": int(np.isnan(arrays["edges_test"]).sum()),
            "edges_retest_nans": int(np.isnan(arrays["edges_retest"]).sum()),
            "nodal_test_nans": int(np.isnan(arrays["nodal_test"]).sum()),
            "nodal_retest_nans": int(np.isnan(arrays["nodal_retest"]).sum()),
            "edges_test_mean": float(np.mean(arrays["edges_test"])),
            "edges_retest_mean": float(np.mean(arrays["edges_retest"])),
            "edges_test_std": float(np.std(arrays["edges_test"])),
            "edges_retest_std": float(np.std(arrays["edges_retest"])),
        }
    ])
    return desc


def compute_nodal_icc(nodal_test: np.ndarray, nodal_retest: np.ndarray) -> np.ndarray:
    n_nodes = nodal_test.shape[1]
    out = np.zeros(n_nodes, dtype=np.float64)
    for j in range(n_nodes):
        X = np.stack([nodal_test[:, j], nodal_retest[:, j]], axis=1)
        out[j] = compute_icc_paper(X)
    return out


def compute_edge_icc(edges_test: np.ndarray, edges_retest: np.ndarray) -> np.ndarray:
    n_edges = edges_test.shape[1]
    out = np.zeros(n_edges, dtype=np.float64)
    for j in range(n_edges):
        X = np.stack([edges_test[:, j], edges_retest[:, j]], axis=1)
        out[j] = compute_icc_paper(X)
    return out


def summarize_icc(values: np.ndarray, what: str, run: str) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "run": run,
            "feature_type": what,
            "n_features": len(values),
            "mean": float(np.nanmean(values)),
            "median": float(np.nanmedian(values)),
            "std": float(np.nanstd(values)),
            "min": float(np.nanmin(values)),
            "max": float(np.nanmax(values)),
            "p05": float(np.nanpercentile(values, 5)),
            "p25": float(np.nanpercentile(values, 25)),
            "p50": float(np.nanpercentile(values, 50)),
            "p75": float(np.nanpercentile(values, 75)),
            "p90": float(np.nanpercentile(values, 90)),
            "p95": float(np.nanpercentile(values, 95)),
        }
    ])


def evaluate_feature_sets(run: str, edges_test: np.ndarray, edges_retest: np.ndarray, icc_edges: np.ndarray) -> pd.DataFrame:
    rows = []

    # Baseline using all edges
    acc_all, S_all, _ = fingerprint_accuracy(edges_test, edges_retest)
    ids_all = identifiability_metrics(S_all)
    rows.append({
        "run": run,
        "feature_set": "all_edges",
        "percentile": np.nan,
        "n_edges": edges_test.shape[1],
        "accuracy": acc_all,
        **ids_all,
    })

    # ICC-thresholded feature sets
    for p in ICC_PERCENTILES:
        mask = percentile_mask(icc_edges, p)
        if mask.sum() == 0:
            continue
        acc, S, _ = fingerprint_accuracy(edges_test[:, mask], edges_retest[:, mask])
        ids = identifiability_metrics(S)
        rows.append({
            "run": run,
            "feature_set": f"icc_top_{100 - p:.0f}pct",
            "percentile": p,
            "n_edges": int(mask.sum()),
            "accuracy": acc,
            **ids,
        })

    return pd.DataFrame(rows)


def save_similarity_heatmap(S: np.ndarray, title: str, path: Path) -> None:
    plt.figure(figsize=(6, 5))
    plt.imshow(S, cmap="viridis", aspect="auto")
    plt.colorbar(label="Pearson similarity")
    plt.title(title)
    plt.xlabel("Retest subject index")
    plt.ylabel("Test subject index")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def save_histogram(values: np.ndarray, title: str, xlabel: str, path: Path, bins: int = 40) -> None:
    plt.figure(figsize=(6, 4))
    plt.hist(values[~np.isnan(values)], bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def analyze_single_run(dataset: HCPFingerprintDataset, run: str) -> Dict[str, object]:
    print(f"\n=== ANALYZING {run} ===")
    rows = dataset.load_run(run)
    rows = qc_filter_rows(rows)
    if len(rows) < 2:
        raise RuntimeError(f"After QC, fewer than 2 subjects remain for run {run}.")

    arrays = stack_run_arrays(rows)
    desc = run_descriptive_checks(run, arrays)

    print(desc.to_string(index=False))

    # Nodal and edge ICC
    icc_nodal = compute_nodal_icc(arrays["nodal_test"], arrays["nodal_retest"])
    icc_edges = compute_edge_icc(arrays["edges_test"], arrays["edges_retest"])

    icc_summary = pd.concat([
        summarize_icc(icc_nodal, "nodal", run),
        summarize_icc(icc_edges, "edge", run),
    ], ignore_index=True)

    # Baseline and ICC-thresholded fingerprinting
    feature_summary = evaluate_feature_sets(run, arrays["edges_test"], arrays["edges_retest"], icc_edges)

    # Similarity matrices for all edges and best ICC threshold
    acc_all, S_all, _ = fingerprint_accuracy(arrays["edges_test"], arrays["edges_retest"])
    top_row = feature_summary.loc[feature_summary["accuracy"].idxmax()]
    if pd.notna(top_row["percentile"]):
        best_mask = percentile_mask(icc_edges, float(top_row["percentile"]))
        _, S_best, _ = fingerprint_accuracy(arrays["edges_test"][:, best_mask], arrays["edges_retest"][:, best_mask])
    else:
        S_best = S_all.copy()

    run_dir = OUT_DIR / run
    run_dir.mkdir(exist_ok=True, parents=True)

    # Save arrays and summaries
    np.save(run_dir / f"{run}_icc_nodal.npy", icc_nodal.astype(np.float32))
    np.save(run_dir / f"{run}_icc_edges.npy", icc_edges.astype(np.float32))
    np.save(run_dir / f"{run}_subjects.npy", arrays["subjects"])
    desc.to_csv(run_dir / f"{run}_descriptives.csv", index=False)
    icc_summary.to_csv(run_dir / f"{run}_icc_summary.csv", index=False)
    feature_summary.to_csv(run_dir / f"{run}_feature_summary.csv", index=False)

    # Save top/bottom features for easy reading
    top_nodal_idx = np.argsort(icc_nodal)[-10:][::-1]
    low_nodal_idx = np.argsort(icc_nodal)[:10]
    top_edges_idx = np.argsort(icc_edges)[-20:][::-1]

    pd.DataFrame({
        "parcel_index": top_nodal_idx,
        "icc": icc_nodal[top_nodal_idx],
    }).to_csv(run_dir / f"{run}_top10_nodal_icc.csv", index=False)

    pd.DataFrame({
        "parcel_index": low_nodal_idx,
        "icc": icc_nodal[low_nodal_idx],
    }).to_csv(run_dir / f"{run}_low10_nodal_icc.csv", index=False)

    pd.DataFrame({
        "edge_index": top_edges_idx,
        "icc": icc_edges[top_edges_idx],
    }).to_csv(run_dir / f"{run}_top20_edge_icc.csv", index=False)

    # Plots
    save_histogram(icc_nodal, f"Nodal ICC distribution ({run})", "ICC", run_dir / f"{run}_nodal_icc_hist.png", bins=30)
    save_histogram(icc_edges, f"Edge ICC distribution ({run})", "ICC", run_dir / f"{run}_edge_icc_hist.png", bins=50)
    save_similarity_heatmap(S_all, f"Identifiability matrix - all edges ({run})", run_dir / f"{run}_similarity_all_edges.png")
    save_similarity_heatmap(S_best, f"Identifiability matrix - best feature set ({run})", run_dir / f"{run}_similarity_best_features.png")

    return {
        "run": run,
        "subjects": arrays["subjects"],
        "arrays": arrays,
        "descriptives": desc,
        "icc_nodal": icc_nodal,
        "icc_edges": icc_edges,
        "icc_summary": icc_summary,
        "feature_summary": feature_summary,
    }


# ==========================================================
# LR VS RL PSEUDO-SITE ANALYSIS
# ==========================================================
def get_run_session_and_phase(run: str) -> Tuple[str, str]:
    # rfMRI_REST1_LR -> (REST1, LR)
    parts = run.split("_")
    session = parts[1]
    phase = parts[2]
    return session, phase


def analyze_lr_rl_pseudosite(dataset: HCPFingerprintDataset) -> pd.DataFrame:
    """
    For each REST session (REST1 and REST2), compare within-subject similarity:
      same-direction test-retest (e.g., REST1_LR_test vs REST1_LR_retest)
      cross-direction within session (e.g., REST1_LR_test vs REST1_RL_retest)

    This does NOT prove or disprove batch effects completely, but it gives a cleaner
    pseudo-site analysis than the original notebook.
    """
    by_run = {run: stack_run_arrays(qc_filter_rows(dataset.load_run(run))) for run in dataset.runs}

    rows = []
    sessions = sorted({get_run_session_and_phase(run)[0] for run in dataset.runs})
    for session in sessions:
        lr_run = f"rfMRI_{session}_LR"
        rl_run = f"rfMRI_{session}_RL"
        if lr_run not in by_run or rl_run not in by_run:
            continue

        lr = by_run[lr_run]
        rl = by_run[rl_run]

        common = sorted(set(lr["subjects"]).intersection(set(rl["subjects"])))
        if len(common) < 2:
            continue

        # reindex into same subject order
        lr_idx = [int(np.where(lr["subjects"] == s)[0][0]) for s in common]
        rl_idx = [int(np.where(rl["subjects"] == s)[0][0]) for s in common]

        same_lr = np.array([
            safe_corr_1d(lr["edges_test"][i], lr["edges_retest"][i])
            for i in lr_idx
        ])
        same_rl = np.array([
            safe_corr_1d(rl["edges_test"][i], rl["edges_retest"][i])
            for i in rl_idx
        ])
        cross_lrtest_rlretest = np.array([
            safe_corr_1d(lr["edges_test"][i], rl["edges_retest"][j])
            for i, j in zip(lr_idx, rl_idx)
        ])
        cross_rltest_lrretest = np.array([
            safe_corr_1d(rl["edges_test"][j], lr["edges_retest"][i])
            for i, j in zip(lr_idx, rl_idx)
        ])

        rows.extend([
            {
                "session": session,
                "comparison": "LR_test_vs_LR_retest",
                "mean_similarity": float(np.mean(same_lr)),
                "std_similarity": float(np.std(same_lr)),
                "n_subjects": len(common),
            },
            {
                "session": session,
                "comparison": "RL_test_vs_RL_retest",
                "mean_similarity": float(np.mean(same_rl)),
                "std_similarity": float(np.std(same_rl)),
                "n_subjects": len(common),
            },
            {
                "session": session,
                "comparison": "LR_test_vs_RL_retest",
                "mean_similarity": float(np.mean(cross_lrtest_rlretest)),
                "std_similarity": float(np.std(cross_lrtest_rlretest)),
                "n_subjects": len(common),
            },
            {
                "session": session,
                "comparison": "RL_test_vs_LR_retest",
                "mean_similarity": float(np.mean(cross_rltest_lrretest)),
                "std_similarity": float(np.std(cross_rltest_lrretest)),
                "n_subjects": len(common),
            },
        ])

        # scatter plot for the main comparison in this session
        fig_path = OUT_DIR / f"{session}_LR_RL_pseudosite_scatter.png"
        plt.figure(figsize=(5, 5))
        plt.scatter(same_lr, cross_lrtest_rlretest, alpha=0.8)
        lo = min(np.min(same_lr), np.min(cross_lrtest_rlretest))
        hi = max(np.max(same_lr), np.max(cross_lrtest_rlretest))
        plt.plot([lo, hi], [lo, hi], linestyle="--")
        plt.xlabel("Same direction: LR test vs LR retest")
        plt.ylabel("Cross direction: LR test vs RL retest")
        plt.title(f"Pseudo-site comparison ({session})")
        plt.tight_layout()
        plt.savefig(fig_path, dpi=200)
        plt.close()

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "lr_rl_pseudosite_summary.csv", index=False)
    return out


# ==========================================================
# OPTIONAL SIMPLE COMBAT-LIKE PLACEHOLDER
# ==========================================================
def zscore_within_batch(X: np.ndarray, batch: np.ndarray) -> np.ndarray:
    """
    Simple batch standardization placeholder.
    This is NOT full ComBat.
    It is here only as a lightweight exploratory step when you want to inspect
    whether LR/RL batch-like shifts affect feature distributions.

    X shape: (n_samples, n_features)
    batch shape: (n_samples,)
    """
    X = np.asarray(X, dtype=np.float64)
    batch = np.asarray(batch)
    out = np.zeros_like(X)
    for b in np.unique(batch):
        idx = np.where(batch == b)[0]
        xb = X[idx]
        mu = xb.mean(axis=0, keepdims=True)
        sd = xb.std(axis=0, keepdims=True)
        sd[sd == 0] = 1.0
        out[idx] = (xb - mu) / sd
    return out


# ==========================================================
# MAIN
# ==========================================================
def main() -> None:
    print("Creating dataset object...")
    dataset = HCPFingerprintDataset(RESULTS_DIR, RESULTS_R_DIR, RUNS)
    print(f"Found {len(dataset.subject_ids)} overlapping subjects.")

    all_run_results = []
    all_desc = []
    all_icc = []
    all_feature_summaries = []

    for run in RUNS:
        result = analyze_single_run(dataset, run)
        all_run_results.append(result)
        all_desc.append(result["descriptives"])
        all_icc.append(result["icc_summary"])
        all_feature_summaries.append(result["feature_summary"])

    desc_df = pd.concat(all_desc, ignore_index=True)
    icc_df = pd.concat(all_icc, ignore_index=True)
    feature_df = pd.concat(all_feature_summaries, ignore_index=True)

    desc_df.to_csv(OUT_DIR / "all_runs_descriptives.csv", index=False)
    icc_df.to_csv(OUT_DIR / "all_runs_icc_summary.csv", index=False)
    feature_df.to_csv(OUT_DIR / "all_runs_feature_summary.csv", index=False)

    # Best feature set per run
    best_per_run = feature_df.sort_values(["run", "accuracy"], ascending=[True, False]).groupby("run", as_index=False).first()
    best_per_run.to_csv(OUT_DIR / "best_feature_set_per_run.csv", index=False)

    # Compare runs visually
    plt.figure(figsize=(8, 4))
    baseline = feature_df[feature_df["feature_set"] == "all_edges"].copy()
    plt.bar(baseline["run"], baseline["accuracy"])
    plt.ylabel("Fingerprint accuracy")
    plt.title("Baseline test-retest fingerprinting accuracy by run")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "baseline_accuracy_by_run.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    for run in RUNS:
        sub = feature_df[(feature_df["run"] == run) & (feature_df["feature_set"] != "all_edges")].sort_values("percentile")
        if len(sub) == 0:
            continue
        plt.plot(sub["percentile"], sub["accuracy"], marker="o", label=run)
    plt.xlabel("ICC percentile cutoff")
    plt.ylabel("Fingerprint accuracy")
    plt.title("ICC threshold sweep by run")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "icc_threshold_sweep_by_run.png", dpi=200)
    plt.close()

    # LR/RL pseudo-site summary
    lr_rl_df = analyze_lr_rl_pseudosite(dataset)

    # Human-readable report text
    report_lines = []
    report_lines.append("HCP resting-state fingerprinting analysis")
    report_lines.append("=" * 50)
    report_lines.append("")
    report_lines.append(f"Number of overlapping subjects discovered: {len(dataset.subject_ids)}")
    report_lines.append("")
    report_lines.append("Baseline all-edge accuracy by run:")
    for _, row in baseline.iterrows():
        report_lines.append(f"  - {row['run']}: accuracy={row['accuracy']:.4f}, I_diff={row['I_diff']:.4f}")
    report_lines.append("")
    report_lines.append("Best feature set per run:")
    for _, row in best_per_run.iterrows():
        report_lines.append(
            f"  - {row['run']}: {row['feature_set']} (percentile={row['percentile']}, n_edges={int(row['n_edges'])}, accuracy={row['accuracy']:.4f})"
        )
    report_lines.append("")
    report_lines.append("LR/RL pseudo-site summary:")
    if len(lr_rl_df) > 0:
        for _, row in lr_rl_df.iterrows():
            report_lines.append(
                f"  - {row['session']} | {row['comparison']}: mean={row['mean_similarity']:.4f}, std={row['std_similarity']:.4f}, n={int(row['n_subjects'])}"
            )
    else:
        report_lines.append("  - Could not compute LR/RL summary.")

    (OUT_DIR / "analysis_report.txt").write_text("\n".join(report_lines), encoding="utf-8")

    print("\nSaved outputs to:", OUT_DIR.resolve())
    print("Done.")


if __name__ == "__main__":
    main()
