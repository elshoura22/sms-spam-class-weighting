# Class imbalance handling in SMS spam detection

Compares no handling, balanced class weighting and SMOTE for Logistic Regression and
linear SVM on TF-IDF features (5x5 repeated stratified cross-validation, seed 42).

## Setup
Tested with Python 3.13.18.

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Run
    python src/run_experiments.py

Takes about 30 seconds on a small cloud machine. It rewrites `results/` and `figures/`.

## Data
`data/sms.tsv`: SMS Spam Collection (Almeida & Gómez Hidalgo, UCI Machine Learning Repository,
https://doi.org/10.24432/C5CC84, CC BY 4.0). This copy is the tab-separated mirror from
https://github.com/justmarkham/pycon-2016-tutorial (data/sms.tsv).

SHA-256: `7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d`

The main loader uses pandas' default quoting: 5,572 records, 5,169 after removing exact
duplicates (4,516 ham, 653 spam). The script also runs a check on all 5,574 lines
(files ending in `_all_lines`).

## Where each paper result comes from
| Paper | File |
|---|---|
| Table 1 | `results/summary.csv` (percent, mean ± population SD) |
| Table 2 | `results/statistical_tests.csv` (differences stored as fractions) |
| Table 3 | `results/errors.csv` |
| Figures 1-5 | `figures/fig1_*.pdf` ... `fig5_*.pdf` |
| Error analysis by length | `results/errors_by_length.csv` |
| Hard messages | `results/hard_messages.csv` |
| Sensitivity check | `results/*_all_lines.csv` |

Note: `hard_messages.csv` and the data contain real SMS text, including adult spam.
