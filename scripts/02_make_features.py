import os
import numpy as np
import pandas as pd

AUDIT_CSV = r"hcp_run_audit.csv"

df = pd.read_csv(AUDIT_CSV)
df = df[df["dtseries_exists"] == True].copy()

index_rows = []
fails = []

def fisher_z(r):
    # avoid inf at r=±1
    r = np.clip(r, -0.999999, 0.999999)
    return np.arctanh(r)

for _, row in df.iterrows():
    dtseries = row["dtseries_path"]
    run_dir = os.path.dirname(dtseries)

    session = row["session"]
    direction = row["direction"]
    run_name = f"rfMRI_{session}_{direction}"

    txt = os.path.join(run_dir, f"{run_name}_FC_corr.txt")
    if not os.path.isfile(txt):
        fails.append((row["subject"], row["dataset"], run_name, "MISSING_FC_TXT", txt))
        continue

    try:
        # 360x360 matrix
        R = np.loadtxt(txt)

        # Fisher z
        Z = fisher_z(R)

        # edges (upper triangle)
        iu = np.triu_indices(Z.shape[0], k=1)
        edges = Z[iu]  # (64620,)

        # nodal strength (mean connections to others, excluding diagonal)
        nodal = (np.sum(Z, axis=1) - np.diag(Z)) / (Z.shape[0] - 1)

        edges_out = os.path.join(run_dir, f"{run_name}_edges_z.npy")
        nodal_out = os.path.join(run_dir, f"{run_name}_nodal_strength_z.npy")

        np.save(edges_out, edges.astype(np.float32))
        np.save(nodal_out, nodal.astype(np.float32))

        index_rows.append({
            "subject": row["subject"],
            "dataset": row["dataset"],       # test/retest
            "session": session,              # REST1/REST2
            "direction": direction,          # LR/RL
            "edges_path": edges_out,
            "nodal_path": nodal_out
        })

        print(f"OK: {row['subject']} {row['dataset']} {run_name}")

    except Exception as e:
        fails.append((row["subject"], row["dataset"], run_name, "FAIL_FEATURES", str(e)))

pd.DataFrame(index_rows).to_csv("features_index.csv", index=False)
pd.DataFrame(fails, columns=["subject","dataset","run","status","info"]).to_csv("02_make_features_log.csv", index=False)

print("\nDone.")
print("Saved: features_index.csv")
print("Saved: 02_make_features_log.csv")
