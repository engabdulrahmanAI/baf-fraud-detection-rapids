# Fraud Detection in Bank Account Opening Applications

GPU-accelerated machine learning on 6 million rows using the RAPIDS ecosystem (cuDF + cuML) and XGBoost.

**Tuwaiq Academy — AI & Data Science Diploma — Scalable Data Science**
Author: Abdulrahman Saud Almuharb · Instructor: Banan Alnemri · August 2026

---

## The problem

A bank cannot manually review every application it receives, and fraud is barely 1% of them. This project does not try to answer *"is this fraud"* — it answers a more useful question:

> Given that a review team can examine only a fixed share of applications, **which** share should it be?

Reviewing the riskiest **5%** of applications recovers **49.1%** of all fraud.

---

## Results

All five models trained on one identical temporal split. Test set is the two most recent months, never seen during training or tuning.

| Model | ROC-AUC | PR-AUC | Train (s) | Predict (s) |
|---|---:|---:|---:|---:|
| **XGBoost tuned** | **0.8855** | **0.1648** | 2.12 | 0.013 |
| XGBoost | 0.8681 | 0.1403 | 3.34 | 0.019 |
| Random Forest | 0.8600 | 0.1300 | 4.45 | 0.109 |
| Logistic Regression | 0.8611 | 0.1269 | 2.57 | 0.002 |
| Gaussian Naive Bayes | 0.8067 | 0.0511 | 3.00 | 0.039 |
| *Random baseline* | *0.5000* | *0.0124* | — | — |

PR-AUC is the primary metric. Accuracy is deliberately excluded: a model labelling every application legitimate scores 98.76% while detecting nothing.

### GPU vs CPU

| Operation | CPU | GPU | Speedup |
|---|---:|---:|---:|
| Read and merge 6 CSV files (6M rows) | 20.93 s | 1.93 s | **10.8×** |
| Random Forest training (776,318 rows) | 180.11 s | 4.37 s | **41.2×** |

GPU utilisation was sampled every 500 ms *during* training: **96.3% mean, 99% peak**, 5,185 MiB of 15,360 MiB used.

### Operating point

| Review capacity | Flagged | Fraud caught | Recall | Precision |
|---:|---:|---:|---:|---:|
| 10% | 22,369 | 1,803 | 65.1% | 8.1% |
| **5%** | **11,185** | **1,361** | **49.1%** | **12.2%** |
| 2% | 4,474 | 851 | 30.7% | 19.0% |
| 1% | 2,237 | 569 | 20.5% | 25.4% |

---

## Key finding: the fraudster looks like the better customer

| Feature | Legitimate | Fraud | Difference |
|---|---:|---:|---:|
| `proposed_credit_limit` | 535.52 | 870.55 | +62.6% |
| `has_other_cards` | 0.240 | 0.090 | −62.4% |
| `phone_home_valid` | 0.466 | 0.272 | −41.7% |
| `credit_risk_score` | 135.37 | 183.59 | +35.6% |
| `prev_address_missing` | 0.742 | 0.921 | +24.2% |
| `income` | 0.571 | 0.691 | +21.0% |

On every conventional creditworthiness measure the fraudulent applicant is *stronger*. What separates them is the systematic absence of verifiable history — no previous address in 92.1% of fraud cases, no other cards with the bank, an invalid home phone.

**This is why the preprocessing mattered more than the model.** Negative values in this dataset encode *"no data recorded"*, not a quantity. Instead of dropping those columns or silently imputing them, each value was imputed **and** flagged. Adding six flag columns raised the baseline PR-AUC by 11% at zero computational cost — a better return than any model substitution in the study.

---

## Repository layout

```
.
├── notebooks/
│   └── BAF_Fraud_Detection.ipynb    # full pipeline, all outputs preserved
├── report/
│   ├── report.tex                   # LaTeX source
│   ├── report.pdf                   # 21-page final report
│   └── figures/                     # 7 charts
├── results/                         # exported CSVs from the notebook
└── README.md
```

---

## Running it

The notebook is built for **Google Colab with a T4 GPU** and needs no setup — the dataset downloads itself from Kaggle with no API key required.

1. Open `notebooks/BAF_Fraud_Detection.ipynb` in Colab
2. `Runtime → Change runtime type → T4 GPU`
3. `Runtime → Run all`

Colab ships RAPIDS preinstalled, so there is no install cell. End-to-end runtime including all five models is under 20 seconds of GPU time.

To rebuild the report:

```bash
cd report && pdflatex report.tex && pdflatex report.tex
```

---

## Dataset

**Bank Account Fraud (BAF)** — published at NeurIPS 2022 by Feedzai Research.
[kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022)

Six files of 1,000,000 rows each. Three provenance facts stated plainly, because each one bounds what the results can claim:

- The data is **CTGAN-generated** from a present-day European bank dataset after anonymisation and differential-privacy noise. It is a realistic simulation, not raw customer records.
- The six files are six **variants** of one base dataset with different controlled bias types — 6M rows are not 6M independent applications.
- Licence **CC BY-NC-ND 4.0** — academic and non-commercial use only.

> Jesus, S., Pombal, J., Alves, D., Cruz, A., Saleiro, P., Ribeiro, R. P., Gama, J., & Bizarro, P. (2022). *Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation.* NeurIPS 35.

---

## Limitations

- Modelling used a **1M stratified sample**; loading, cleaning and the read benchmark used all 6M rows.
- CPU benchmark figures are **extrapolated** from smaller measurements, not measured end to end. The extrapolation is conservative — real CPU time would be higher and the speedup larger.
- **Fairness was not measured.** The dataset carries age band, employment status and income, and was designed with controlled bias. Until that analysis is done, this is a research artefact and not a deployable system.
- At the 5% threshold, roughly **seven of every eight flagged applicants are innocent**. That is defensible only if a flag triggers human review rather than automatic rejection.

---

## Stack

`RAPIDS cuDF` · `RAPIDS cuML` · `XGBoost (GPU)` · `CuPy` · `scikit-learn` · `matplotlib` · `LaTeX`
Hardware: NVIDIA Tesla T4 (15,360 MiB)
