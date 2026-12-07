# Week 4 Training Gate — Leakage-Free Industrial ML & TTF Pipeline

## Project Structure
- `pipeline.py`: End-to-end causal segmentation, multi-regime healthy baseline fitting, walk-forward TTF evaluation (failing + right-censored), EWMA $\alpha$ sensitivity, and diagnostic plotting.
- `test_pipeline.py`: Automated `pytest` suite (13 unit tests) validating zero future leakage, horizon-adjusted TTF jitter, conditional asymmetric error with coverage tracking, right-censoring, and edge cases.
- `one_pager.md`: Technical summary of methodology, metrics, sensitivity analysis, and limitations.
- `Week_4.ipynb`: Daily exploratory exercises (Monday–Thursday).

---

## 1. Installation
Tested on **Python 3.11.9**. Install the pinned dependencies:
```bash
pip install numpy==1.26.4 pandas==2.2.2 scikit-learn==1.5.1 matplotlib==3.9.0 pytest==9.2.0 ruff==0.17.6