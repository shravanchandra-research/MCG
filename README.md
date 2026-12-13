# OPM-MCG Fuzzy Digital Twin & Value of Information (VoI)

Official simulation codebase, verification suite, and manuscript figures for the **OPM-MCG Fuzzy Digital Twin Value of Information (VoI)** framework.

## Repository Structure

- `src/opm_mcg_dt/`: Core Python package (`fuzzy_twin.py`, `voi_dp.py`, `allocation.py`, `queueing.py`, `simulator.py`, `evaluation.py`)
- `scripts/run_journal_revision_v1.py`: Primary 30-replicate benchmark and statistical evaluation script
- `tests/test_journal_revision_v1.py`: Verification and unit test suite
- `manuscript/`: Journal revision manuscript and Figures 1-8 (`manuscript/figures/`)

## Quick Start (Windows Command Prompt)

```cmd
pip install -r requirements.txt
set PYTHONPATH=src
python scripts\\run_journal_revision_v1.py
```

## Key Benchmark Results (N = 30 Replicates)

- **Fuzzy VoI (Isotonic) Net Benefit:** 141.32 (SD = 3.24)
- **Fuzzy VoI (Rule-In) Net Benefit:** 141.32
- **No MCG Baseline Net Benefit:** 141.13 (Holm-adjusted p = 0.0188 t-test, p = 0.0248 Wilcoxon)
- **Random Baseline Net Benefit:** 141.06 (Holm-adjusted p = 0.0080 t-test, p = 0.0075 Wilcoxon)
- **Mean DP Eligibility Rate:** 14.14% | **Mean Scan Rate:** 14.12%
