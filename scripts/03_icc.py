import numpy as np
import pandas as pd
import os

FEATURES_CSV = "features_index.csv"

# -------------------------
# ICC(3,1) for k=2 (test vs retest)
# X shape: (n_subjects, 2)
# -------------------------
def icc_3_1_k2(X: np.ndarray) -> np.ndarray:
    """
    Compute ICC(3,1) (two-way mixed, consistency) for many features at once.
    X: array (n_subjects, 2) or (n_subjects, 2, n_features)
       We'll pass X as (n_subjects, 2, n_features) and return (n_features,).
    """
    # ensure float
    X = X.astype(np.float64)

    n, k, p = X.shape
    # subject means
    mean_subj = X.mean(axis=1)           # (n, p)
    # grand mean
    mean_all = X.mean(axis=(0, 1))       # (p,)

    # MSR (between subjects)
    MSR = (k * ((mean_subj - mean_all) ** 2).sum(axis=0)) / (n - 1)

    # MSE (residual)
    resid = X - mean_subj[:, None, :]    # subtract subject mean
    MSE = ((resid ** 2).sum(axis=(0, 1))) / (n * (k - 1))

    # ICC(3,1)
    ICC = (MSR - MSE) / (MSR + (k - 1) * MSE)

    return ICC

# -------------------------
# load index
# -------------------------
df = pd.read_csv(FEATURES_CSV)

# sanity
required_cols = {"subject", "dataset", "session", "direction", "edges_path", "nodal_path"}
missing = required_cols - set(df.columns)
if missing:
    raise ValueError(f"features_index.csv missing columns: {missing}")

# We will compute ICC separately for LR and RL
directions = ["LR", "RL"]

# Output folders
out_dir = os.path.join(os.getcwd(), "ICC_outputs")
os.makedirs(out_dir, exist_ok=True)

summary_rows = []

for direction in directions:
    # Select rows for this direction
    dfd = df[df["direction"] == direction].copy()

    # Build pairs:
    #   test + REST1  (measurement 1)
    #   retest + REST2 (measurement 2)
    m1 = dfd[(dfd["dataset"] == "test") & (dfd["session"] == "REST1")].copy()
    m2 = dfd[(dfd["dataset"] == "retest") & (dfd["session"] == "REST2")].copy()

    # inner merge on subject ensures only subjects with both
    paired = pd.merge(
        m1[["subject", "edges_path", "nodal_path"]],
        m2[["subject", "edges_path", "nodal_path"]],
        on="subject",
        suffixes=("_m1", "_m2"),
        how="inner"
    )

    subjects_used = paired["subject"].tolist()
    n_subj = len(subjects_used)

    if n_subj == 0:
        print(f"[{direction}] No paired subjects found. Skipping.")
        continue

    print(f"\n[{direction}] Paired subjects: {n_subj}")

    # -------------------------
    # Load all edges into arrays (n_subj, 2, n_edges)
    # -------------------------
    edges_list_m1 = []
    edges_list_m2 = []
    nodal_list_m1 = []
    nodal_list_m2 = []

    for _, r in paired.iterrows():
        e1 = np.load(r["edges_path_m1"])
        e2 = np.load(r["edges_path_m2"])
        n1 = np.load(r["nodal_path_m1"])
        n2 = np.load(r["nodal_path_m2"])

        edges_list_m1.append(e1)
        edges_list_m2.append(e2)
        nodal_list_m1.append(n1)
        nodal_list_m2.append(n2)

    E1 = np.stack(edges_list_m1, axis=0)  # (n_subj, n_edges)
    E2 = np.stack(edges_list_m2, axis=0)
    N1 = np.stack(nodal_list_m1, axis=0)  # (n_subj, 360)
    N2 = np.stack(nodal_list_m2, axis=0)

    # pack as (n_subj, 2, p)
    X_edges = np.stack([E1, E2], axis=1)
    X_nodal = np.stack([N1, N2], axis=1)

    # compute ICC
    icc_edges = icc_3_1_k2(X_edges)   # (64620,)
    icc_nodal = icc_3_1_k2(X_nodal)   # (360,)

    # save
    edges_out = os.path.join(out_dir, f"ICC_edges_{direction}.npy")
    nodal_out = os.path.join(out_dir, f"ICC_nodal_{direction}.npy")
    np.save(edges_out, icc_edges.astype(np.float32))
    np.save(nodal_out, icc_nodal.astype(np.float32))

    # also save quick CSV summaries
    edges_csv = os.path.join(out_dir, f"ICC_edges_{direction}_summary.csv")
    nodal_csv = os.path.join(out_dir, f"ICC_nodal_{direction}.csv")

    # summary stats for edges
    edges_summary = pd.DataFrame([{
        "direction": direction,
        "n_subjects": n_subj,
        "n_edges": icc_edges.size,
        "mean": float(np.nanmean(icc_edges)),
        "median": float(np.nanmedian(icc_edges)),
        "min": float(np.nanmin(icc_edges)),
        "max": float(np.nanmax(icc_edges)),
        "pct_gt_0_4": float(np.mean(icc_edges > 0.4)),
        "pct_gt_0_6": float(np.mean(icc_edges > 0.6)),
    }])
    edges_summary.to_csv(edges_csv, index=False)

    # nodal full values (parcel index 1..360)
    nodal_df = pd.DataFrame({
        "parcel": np.arange(1, icc_nodal.size + 1),
        "ICC": icc_nodal
    })
    nodal_df.to_csv(nodal_csv, index=False)

    summary_rows.append(edges_summary.iloc[0].to_dict())

    print(f"[{direction}] Saved:")
    print("  ", edges_out)
    print("  ", nodal_out)
    print("  ", edges_csv)
    print("  ", nodal_csv)

# overall summary
if summary_rows:
    pd.DataFrame(summary_rows).to_csv(os.path.join(out_dir, "ICC_overall_summary.csv"), index=False)
    print("\nSaved overall summary: ICC_outputs\\ICC_overall_summary.csv")
else:
    print("\nNo ICC outputs created.")
