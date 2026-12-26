# Test-retest reliability and fingerprinting of resting-state fMRI

How stable is a person's functional connectivity between two scans, and does keeping only the most stable connections make it easier to recognise them? This project looks at both questions in the Human Connectome Project (HCP) Young Adult test-retest data. It started as an independent study at Tulane University on quality control and harmonization of neuroimaging data.

## Method

1. Parcellate the ICA-FIX denoised scans with the Glasser atlas (360 regions) in Connectome Workbench
2. Correlate every pair of regions and apply Fisher's z (64,620 connections per scan)
3. Measure the reliability of each connection across test and retest with the intraclass correlation (ICC)
4. Match each test scan to a retest scan (connectome fingerprinting), with all connections and with the most reliable ones

## Results (24 subjects)

| Run | Mean edge ICC | Matching accuracy, all connections |
|---|---|---|
| REST1 LR | 0.28 | 75% |
| REST1 RL | 0.27 | 71% |
| REST2 LR | 0.33 | 96% |
| REST2 RL | 0.29 | 71% |

Reliability varies a lot from one connection to another. Matching improves to 96-100% with the most reliable connections.

![ICC threshold sweep](results/icc_threshold_sweep_by_run.png)

**How to read that improvement:** the reliable connections were chosen on the same 24 subjects used for the matching, and the cut-off shown as best was picked afterwards. The gain is therefore optimistic, and needs checking on subjects who were not used for the selection.

## Data

HCP data are not included. They are available from [ConnectomeDB](https://db.humanconnectome.org) after accepting the data use terms.

## Running it

```bash
pip install -r requirements.txt
export HCP_TEST_DIR=/path/to/test
export HCP_RETEST_DIR=/path/to/retest
export HCP_SUBJECTS=subjects.txt       # one subject ID per line
export GLASSER_DLABEL=/path/to/glasser.dlabel.nii
export WB_COMMAND=wb_command

python scripts/audit_hcp_runs.py      # which runs are there
python scripts/parcellate_hcp.py      # dense time series to 360 regions
python scripts/01_make_fc.py
python scripts/02_make_features.py
python scripts/05_full_analysis.py    # the results above
```

`03_icc.py` and `04_fingerprinting.py` are an earlier version that pairs test REST1 with retest REST2.

## Author

Petra Dos Santos
