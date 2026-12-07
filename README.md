# Week 4 Training Gate — Leakage-Free Industrial ML & TTF Pipeline

## Project Structure
- `pipeline.py`: End-to-end causal segmentation, multi-regime healthy baseline fitting, walk-forward TTF evaluation (failing + right-censored), EWMA $\alpha$ sensitivity, and diagnostic plotting.
- `test_pipeline.py`: Comprehensive `pytest` suite (9 unit tests) validating zero future leakage, infinite-prediction coverage, right-censoring, and edge cases.
- `ONE_PAGER.md`: Concise technical summary of methodology, metrics, sensitivity analysis, and limitations.
- `Week_4.ipynb`: Standalone daily exploratory exercises (Mon–Thu).

## Environment & Reproduction
Tested on **Python 3.11.9** with the following pinned dependencies:
```bash
pip install numpy==1.26.4 pandas==2.2.2 scikit-learn==1.5.1 matplotlib==3.9.0 pytest==9.2.0 ruff==0.17.6