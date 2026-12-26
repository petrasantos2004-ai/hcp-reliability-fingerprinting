import os
import subprocess
import pandas as pd

# -------------------------
# paths
# -------------------------
WB = os.environ.get("WB_COMMAND", "wb_command")

ATLAS = os.environ["GLASSER_DLABEL"]  # Glasser 360 .dlabel.nii file

AUDIT_CSV = r"hcp_run_audit.csv"  # assumes you are running from same folder where csv is

# -------------------------
# load audit
# -------------------------
df = pd.read_csv(AUDIT_CSV)

# keep only valid dtseries
df = df[df["dtseries_exists"] == True].copy()

# -------------------------
# run parcellation
# -------------------------
logs = []

for idx, row in df.iterrows():
    dtseries = row["dtseries_path"]
    run_dir = os.path.dirname(dtseries)

    # output name
    session = row["session"]      # REST1 / REST2
    direction = row["direction"]  # LR / RL
    run_name = f"rfMRI_{session}_{direction}"

    out_ptseries = os.path.join(run_dir, f"{run_name}_Glasser360.ptseries.nii")

    # skip if already exists
    if os.path.isfile(out_ptseries):
        logs.append((row["subject"], row["dataset"], run_name, "SKIP_exists", out_ptseries))
        continue

    cmd = [
        WB,
        "-cifti-parcellate",
        dtseries,
        ATLAS,
        "COLUMN",
        out_ptseries
    ]

    try:
        print("Running:", " ".join(cmd))
        res = subprocess.run(cmd, capture_output=True, text=True)

        if res.returncode == 0:
            logs.append((row["subject"], row["dataset"], run_name, "OK", out_ptseries))
        else:
            logs.append((row["subject"], row["dataset"], run_name, "FAIL", res.stderr[:3000]))

    except Exception as e:
        logs.append((row["subject"], row["dataset"], run_name, "ERROR", str(e)))

# -------------------------
# save log
# -------------------------
log_df = pd.DataFrame(logs, columns=["subject", "dataset", "run", "status", "info"])
log_df.to_csv("parcellation_log.csv", index=False)

print("\nDone. Log saved to parcellation_log.csv")
