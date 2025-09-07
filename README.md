# Helpdesk Cleaning & GAN Prep

This repo contains scripts to clean the 4TU Helpdesk event log and prepare it for LSTM+GAN experiments.

## Data
- **Source (not included):** 4TU Data Center – “Helpdesk” event log.
- **How to use:**
  1. Download the original CSV to `data/raw/finale.csv`.
  2. Run: `python scripts/clean_helpdesk.py`.
  3. Output: `data/processed/helpdesk_clean.csv` plus mappings in `mappings/`.


## Repro
```bash
python scripts/clean_helpdesk.py
