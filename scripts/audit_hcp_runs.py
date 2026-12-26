import os
import pandas as pd

# -------------------------
# LISTA DE SUJEITOS (24)
# -------------------------
# one HCP subject ID per line; the list is not shared in this repository
with open(os.environ.get("HCP_SUBJECTS", "subjects.txt")) as f:
    subjects = [line.strip() for line in f if line.strip()]

# -------------------------
# BASE PATHS
# -------------------------
BASE_TEST = os.environ.get("HCP_TEST_DIR", "results")
BASE_RETEST = os.environ.get("HCP_RETEST_DIR", "results_r")

# -------------------------
# RUNS TO CHECK
# -------------------------
runs = [
    ("REST1", "LR"),
    ("REST1", "RL"),
    ("REST2", "LR"),
    ("REST2", "RL"),
]

records = []

# -------------------------
# AUDITORIA
# -------------------------
for sub in subjects:
    for dataset, base, suffix in [
        ("test", BASE_TEST, ""),
        ("retest", BASE_RETEST, "r")
    ]:
        root = os.path.join(
            base,
            f"{sub}{suffix}_Rest3TRecommended",
            sub,
            "MNINonLinear",
            "Results"
        )

        for session, direction in runs:
            run_name = f"rfMRI_{session}_{direction}"
            run_dir = os.path.join(root, run_name)

            run_dir_exists = os.path.isdir(run_dir)

            dtseries_exists = False
            dtseries_path = ""

            if run_dir_exists:
                # procurar qualquer dtseries válido do HCP
                dtseries_files = [
                    f for f in os.listdir(run_dir)
                    if f.startswith(run_name)
                    and "Atlas_MSMAll" in f
                    and f.endswith(".dtseries.nii")
                ]

                if len(dtseries_files) > 0:
                    dtseries_exists = True
                    dtseries_path = os.path.join(run_dir, dtseries_files[0])

            records.append({
                "subject": sub,
                "dataset": dataset,
                "session": session,
                "direction": direction,
                "run_dir_exists": run_dir_exists,
                "dtseries_exists": dtseries_exists,
                "dtseries_path": dtseries_path
            })

# -------------------------
# GUARDAR CSV
# -------------------------
df = pd.DataFrame(records)
df.to_csv("hcp_run_audit.csv", index=False)

print("Audit finished. File saved as hcp_run_audit.csv")
