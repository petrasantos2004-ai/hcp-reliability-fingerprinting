# HCP rs-fMRI Reliability + Fingerprinting Pipeline

This repo contains scripts to:
1) audit HCP rs-fMRI test/retest files,
2) parcellate dtseries -> ptseries (Glasser 360),
3) compute FC and extract features (edges + nodal strength),
4) compute ICC(3,1) test–retest reliability,
5) run connectome fingerprinting using all edges vs reliability-selected subsets.

## Data (not included)
HCP data are not included. Scripts assume local folders like:

- `C:\Users\petra\Downloads\results\...` (test)
- `C:\Users\petra\Downloads\results_r\...` (retest)

## External dependency
Connectome Workbench (`wb_command`) is required for parcellation and FC correlation steps.

## Run order
From the repo root:

1. Audit:
   - `python scripts/00_audit_runs.py`  -> creates `hcp_run_audit.csv`

2. Parcellation (dtseries -> ptseries):
   - `python scripts/01_parcellation.py`

3. FC:
   - `python scripts/02_make_fc.py`

4. Features:
   - `python scripts/03_make_features.py` -> creates `features_index.csv`

5. ICC:
   - `python scripts/04_icc.py` -> outputs in `ICC_outputs/`

6. Fingerprinting:
   - `python scripts/05_fingerprinting.py` -> `fingerprinting_results.csv`

## Python environment
Install requirements:
```bash
pip install -r requirements.txt
