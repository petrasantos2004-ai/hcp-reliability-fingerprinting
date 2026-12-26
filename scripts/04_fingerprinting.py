import numpy as np
import pandas as pd
import os

FEATURES_CSV = "features_index.csv"
ICC_DIR = r"ICC_outputs"

# thresholds / subsets to test
ICC_THRESHOLDS = [None, 0.4, 0.6]  # None = all edges
TOP_PCTS = [None, 0.05, 0.10]      # None = no top% filter

def load_pairs(df, direction):
    dfd = df[df["direction"] == direction].copy()

    m1 = dfd[(dfd["dataset"] == "test") & (dfd["session"] == "REST1")].copy()
    m2 = dfd[(dfd["dataset"] == "retest") & (dfd["session"] == "REST2")].copy()

    paired = pd.merge(
        m1[["subject", "edges_path"]],
        m2[["subject", "edges_path"]],
        on="subject",
        suffixes=("_m1", "_m2"),
        how="inner"
    ).sort_values("subject")

    return paired

def corr_matrix(A, B):
    """
    Correlation between rows of A (n x p) and rows of B (n x p).
    Returns n x n matrix.
    """
    # z-score each row
    A = A - A.mean(axis=1, keepdims=True)
    B = B - B.mean(axis=1, keepdims=True)

    A_std = np.linalg.norm(A, axis=1, keepdims=True)
    B_std = np.linalg.norm(B, axis=1, keepdims=True)

    # avoid divide by zero
    A_std[A_std == 0] = 1.0
    B_std[B_std == 0] = 1.0

    A = A / A_std
    B = B / B_std

    return A @ B.T  # cosine on centered vectors = correlation

def evaluate_identifiability(S):
    """
    S: similarity matrix (n x n), rows=test, cols=retest
    Returns accuracy, ranks, margins
    """
    n = S.shape[0]
    # predicted match = argmax over columns
    pred = np.argmax(S, axis=1)
    acc = float(np.mean(pred == np.arange(n)))

    # rank of true match (1=best)
    ranks = []
    margins = []
    for i in range(n):
        order = np.argsort(S[i])[::-1]  # descending
        rank = int(np.where(order == i)[0][0]) + 1
        ranks.append(rank)

        self_corr = S[i, i]
        best_other = np.max(np.delete(S[i], i))
        margins.append(float(self_corr - best_other))

    return acc, np.array(ranks), np.array(margins)

def subset_edges(icc, icc_thr=None, top_pct=None):
    idx = np.arange(icc.size)

    if icc_thr is not None:
        idx = idx[icc > icc_thr]

    if top_pct is not None:
        k = int(np.ceil(top_pct * icc.size))
        # take top k by ICC
        top_idx = np.argsort(icc)[::-1][:k]
        if icc_thr is not None:
            # intersection
            idx = np.intersect1d(idx, top_idx)
        else:
            idx = top_idx

    return idx

def run_direction(direction):
    df = pd.read_csv(FEATURES_CSV)
    pairs = load_pairs(df, direction)
    subjects = pairs["subject"].tolist()
    n = len(subjects)

    print(f"\n[{direction}] subjects paired: {n}")

    # load ICC for this direction
    icc_path = os.path.join(ICC_DIR, f"ICC_edges_{direction}.npy")
    icc = np.load(icc_path)

    # load all edges into matrices
    X_test = []
    X_retest = []
    for _, r in pairs.iterrows():
        X_test.append(np.load(r["edges_path_m1"]))
        X_retest.append(np.load(r["edges_path_m2"]))

    X_test = np.stack(X_test, axis=0).astype(np.float64)    # (n, p)
    X_retest = np.stack(X_retest, axis=0).astype(np.float64)

    results = []

    # Evaluate combinations:
    for thr in ICC_THRESHOLDS:
        for top_pct in TOP_PCTS:
            if thr is None and top_pct is None:
                label = "all_edges"
                idx = np.arange(icc.size)
            elif thr is not None and top_pct is None:
                label = f"ICC_gt_{thr}"
                idx = subset_edges(icc, icc_thr=thr, top_pct=None)
            elif thr is None and top_pct is not None:
                label = f"top_{int(top_pct*100)}pct_ICC"
                idx = subset_edges(icc, icc_thr=None, top_pct=top_pct)
            else:
                label = f"ICC_gt_{thr}_and_top_{int(top_pct*100)}pct"
                idx = subset_edges(icc, icc_thr=thr, top_pct=top_pct)

            if idx.size < 10:
                # too few features
                continue

            A = X_test[:, idx]
            B = X_retest[:, idx]

            S = corr_matrix(A, B)
            acc, ranks, margins = evaluate_identifiability(S)

            results.append({
                "direction": direction,
                "subset": label,
                "n_subjects": n,
                "n_edges_used": int(idx.size),
                "accuracy": acc,
                "median_rank": float(np.median(ranks)),
                "mean_rank": float(np.mean(ranks)),
                "median_margin": float(np.median(margins)),
                "mean_margin": float(np.mean(margins))
            })

            print(f"[{direction}] {label}: edges={idx.size} acc={acc:.3f} median_rank={np.median(ranks):.1f}")

    return results

all_results = []
all_results.extend(run_direction("LR"))
all_results.extend(run_direction("RL"))

out_df = pd.DataFrame(all_results)
out_df.to_csv("fingerprinting_results.csv", index=False)

print("\nSaved: fingerprinting_results.csv")
