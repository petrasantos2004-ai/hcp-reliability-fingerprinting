import os
import subprocess
import pandas as pd

WB = os.environ.get("WB_COMMAND", "wb_command")
AUDIT_CSV = r"hcp_run_audit.csv"

df = pd.read_csv(AUDIT_CSV)
df = df[df["dtseries_exists"] == True].copy()

runs_done = 0
fails = []

for _, row in df.iterrows():
    dtseries = row["dtseries_path"]
    run_dir = os.path.dirname(dtseries)

    session = row["session"]
    direction = row["direction"]
    run_name = f"rfMRI_{session}_{direction}"

    ptseries = os.path.join(run_dir, f"{run_name}_Glasser360.ptseries.nii")
    if not os.path.isfile(ptseries):
        fails.append((row["subject"], row["dataset"], run_name, "MISSING_PTSERIES", ptseries))
        continue

    dconn = os.path.join(run_dir, f"{run_name}_FC_corr.dconn.nii")
    txt   = os.path.join(run_dir, f"{run_name}_FC_corr.txt")

    # skip if already exists
    if os.path.isfile(txt):
        runs_done += 1
        continue

    # 1) correlation
    cmd1 = [WB, "-cifti-correlation", ptseries, dconn]
    res1 = subprocess.run(cmd1, capture_output=True, text=True)
    if res1.returncode != 0:
        fails.append((row["subject"], row["dataset"], run_name, "FAIL_CORR", res1.stderr[:3000]))
        continue

    # 2) convert to text
    cmd2 = [WB, "-cifti-convert", "-to-text", dconn, txt]
    res2 = subprocess.run(cmd2, capture_output=True, text=True)
    if res2.returncode != 0:
        fails.append((row["subject"], row["dataset"], run_name, "FAIL_TOTEXT", res2.stderr[:3000]))
        continue

    runs_done += 1
    print(f"OK: {row['subject']} {row['dataset']} {run_name}")

pd.DataFrame(fails, columns=["subject","dataset","run","status","info"]).to_csv("01_make_fc_log.csv", index=False)
print(f"\nDone. FC text generated for {runs_done} runs.")
print("Log saved: 01_make_fc_log.csv")
