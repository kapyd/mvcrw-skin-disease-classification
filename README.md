# MV-CRW: Two Examinations, One Explainable Diagnosis

A multi-view, class-reliability weighted ensemble (MV-CRW) for classifying six erythemato-squamous skin diseases from the UCI Dermatology dataset.

Final project, Introduction to Machine Learning. Group 10: Reza Dwi Rahayu, Kahfi Galih Putra Yudha, Chyntia Dwi Rahma. Lecturer: Mohammad Iqbal, S.Si., M.Si., Ph.D.

Paper (Overleaf): `https://www.overleaf.com/project/6b1ead3d0d2bcc6808f17ac3/share#65dd0e54c146019f80496d1cb41a54801a470249f4d2fdb4`

## Question

Doctors diagnose these six diseases from two examinations: a clinical examination and a skin biopsy (histopathology). Can one model use both examinations, stay as accurate as the best tuned baseline, and show which examination drove each diagnosis?

## Dataset

- UCI Dermatology (Ilter & Güvenir, 1998), via Kaggle: [olcaybolat1/dermatology-dataset-classification](https://www.kaggle.com/datasets/olcaybolat1/dermatology-dataset-classification)
- 366 patients, 6 classes (112 to 20 patients per class), 34 features
- 12 clinical features (11 ordinal codes + age) and 22 histopathological features
- 8 missing ages, no duplicated rows

The dataset is not included in this repository. Download it from Kaggle.

## Method

MV-CRW changes a soft-voting ensemble in three places:

1. **One team per examination.** Team C sees the 12 clinical features, team H the 22 histopathological features, team A all 34. Each team is a logistic regression plus Extra Trees (300 trees), with probabilities averaged. All teams run for every patient; it is not a cascade.
2. **A weight per team and disease.** Weights come from each team's class-wise Brier score on inner out-of-fold predictions of the training patients only: `w[t,c] = 1 / (B[t,c] + 0.001)`, normalised so the weights for each disease sum to 1.
3. **Thermometer coding.** Each step of a 0-3 ordinal code gets its own weight in the logistic regressions.

Temperature scaling, fitted on training folds, calibrates the fused probabilities without changing any prediction.

## Evaluation

- Hold-out 80/20 (74 test patients) as a sanity check
- Repeated stratified CV, 5 folds x 3 repeats = 15 train/test splits, as the main evidence
- Six baselines tuned inside each training set (logistic regression, decision tree, random forest, SVM, gradient boosting, Extra Trees), the earlier OACSH model, and five ablation variants
- Macro-F1 as the main metric, plus log-loss, Brier score and ECE
- Corrected resampled t-test (Nadeau & Bengio, 2003)

## Results

| Hypothesis | Finding | Key number |
|---|---|---|
| H1 Accuracy | Matches the best tuned baseline, does not beat it | macro-F1 0.9795 vs Extra Trees 0.9807 (p = 0.87) |
| H2 Overfitting | Out-of-fold matches test; the gap stays small | OOF 0.977, test 0.980 |
| H3 Examinations | Histopathology carries the diagnosis; clinical signs matter for classes 4 and 6 | macro-F1 drops 0.758 without histopathology, 0.119 without clinical |
| H4 Trust | Exact evidence shares; agreement between examinations flags reliable predictions; calibrated probabilities | 99.8% vs 89.3% accuracy; ECE 0.083 to 0.007 |

No comparison between MV-CRW and another model is statistically significant. One confident mistake (probability 0.99) remains in the hold-out set.

## Repository contents

```
mvcrw_dermatology.ipynb   notebook, run on Kaggle, outputs included
outputs/                  CSV results (CV metrics, t-tests, ablation, weights, calibration, ...)
outputs/figures/          fig1 to fig12
requirements.txt
```

## How to run

**On Kaggle:** open the notebook, add the dataset with "Add Input", and run all cells. The notebook finds the CSV under `/kaggle/input`.

**Locally:**

```
pip install -r requirements.txt
```

Put `dermatology_database_1.csv` next to the notebook, or set the environment variable `DERM_CSV` to its path, then run all cells.

`REPEATS = 3` gives the 15 outer folds used in the paper; `REPEATS = 1` is a quicker trial run. The full run took about 11 minutes for the main cross-validation on Kaggle, plus a few minutes for the sensitivity and learning-curve checks.

Tested with Python packages scikit-learn 1.6.1, numpy 2.1.3 and pandas 2.3.3.

## Limitations

366 patients from one source, no external validation, fixed model settings, and every patient needs biopsy features. This is a research and teaching project, not a clinical tool.

## References

- Brier, G. W. (1950). Verification of forecasts expressed in terms of probability.
- Güvenir, H. A., Demiröz, G., & Ilter, N. (1998). Learning differential diagnosis of erythemato-squamous diseases using voting feature intervals.
- Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error.
