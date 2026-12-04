# Sewage screening depth and follow-up calibration

Core statistical code for *Predicting later detections in sewage resistomes as screening and follow-up depths change*.

Install the dependencies with `python -m pip install -r requirements.txt`. The analysis uses one million total fragments as the unit of sequencing effort.

* `mixture.py` implements conditional mixture updating, the probability of a subsequent detection and the capped endpoint-count likelihood (Equations 1–3). Inputs are supplied mixture parameters, effort and endpoint counts.
* `paired_scores.py` evaluates two sets of probability predictions on identical binary outcomes. It reports mean log-loss and Brier-score differences and percentile intervals from 4,000 shared block resamples. The sign is reference minus comparator. For exact interval reproduction, the order of the sorted block labels must match the original grouping.
* `summarize_workbook.py` reconstructs singleton support, the change in the 2016–2019 detection trend after equalizing effort, long-follow-up and deep-screen calibration, the sensitivity to withholding historical features, and observed and predicted frequencies in repeat runs from the article’s supplementary workbook.

Run `python summarize_workbook.py Supplementary_Data_1.xlsx` with a local copy of the accompanying workbook. Run `python paired_scores.py paired_predictions.csv` with one complete row per at-risk observation and columns `block`, `observed`, `reference` and `comparator`. Both prediction columns must describe the same screen draw and observation. A specimen may appear in more than one draw.

The workbook contains aggregate results. Re-estimating paired intervals from individual predictions requires the corresponding matched prediction rows. The underlying integer-count release is documented in [Global Sewage 3](https://doi.org/10.5281/zenodo.14652833).
