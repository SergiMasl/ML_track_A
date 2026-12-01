# Comparative Machine Learning Models for Diabetes Progression and Breast Tumor Classification

Final project (Track A) for **BINF 6210/8210: Machine Learning for Bioinformatics**, UNC Charlotte.

We compare linear regression, logistic regression, decision trees, random forests and multilayer perceptrons (MLPs) on two biomedical prediction problems bundled with scikit-learn:

| Task | Dataset | Samples × predictors | Models | Primary metric |
|---|---|---|---|---|
| Regression | Diabetes progression (`load_diabetes`) | 442 × 10 | Linear regression, decision tree, random forest, MLP | RMSE |
| Binary classification | Wisconsin Diagnostic Breast Cancer (`load_breast_cancer`) | 569 × 30 | Logistic regression, decision tree, random forest, MLP | ROC AUC |

In the classification task, **malignant = 1 (positive class)** and benign = 0. This reverses scikit-learn's original coding.

## Main findings

- **Diabetes:** linear regression (CV RMSE 55.4 ± 2.4) is statistically tied with the best MLP (55.3 ± 2.3, `alpha = 10`). Both beat the random forest (58.3) and the decision tree (63.0). The most important predictors are BMI, log serum triglycerides (s5) and blood pressure.
- **Breast cancer:** logistic regression (`C = 1`) and the MLP tie exactly on CV ROC AUC (0.9958). The random forest scores 0.9889 and the decision tree 0.9637. The MLP has the highest sensitivity (CV 0.965). The most important predictors are concave points, nuclear size and worst texture.
- **Complexity:**
  - Decision-tree CV RMSE is lowest at depth 2 and gets worse with more depth (overfitting).
  - MLP CV AUC changes little for `alpha` between 1e-4 and 1, peaks around `alpha` ≈ 1–3, and declines when regularization is too strong.
  - In both tasks, the more complex models did not generalize better.

## Environment

Results were produced with **Python 3.9.6** on macOS. All package versions are pinned in [requirements.txt](requirements.txt):

| Package | Version |
|---|---|
| numpy | 2.0.2 |
| pandas | 2.3.3 |
| scipy | 1.13.1 |
| scikit-learn | 1.6.1 |
| matplotlib | 3.9.4 |
| seaborn | 0.13.2 |
| jupyterlab | 4.5.11 |
| ipykernel | 6.31.0 |
| nbconvert / nbclient / nbformat | 7.17.2 / 0.10.2 / 5.10.4 |

Both notebooks print the versions they used in their first code cell.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Optional: register the environment as a named Jupyter kernel
python -m ipykernel install --user --name ml_track_a --display-name "Python (ML_track_A)"
```

No data download is needed. Both datasets ship with scikit-learn.

## Running the notebooks

Each notebook runs from top to bottom without manual steps.

**Interactively:**

```bash
jupyter lab
```

Open `notebooks/regression.ipynb` and `notebooks/classification.ipynb`, choose the *Python (ML_track_A)* kernel (or any kernel using this environment), and select *Run → Run All Cells*.

**From the command line** (re-executes and saves the outputs in place):

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 regression.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 classification.ipynb
```

Approximate run times on a laptop CPU: `regression.ipynb` takes about 1–2 minutes and `classification.ipynb` about 3–5 minutes. Keep the machine awake during command-line runs; sleep pauses execution. The notebooks run independently of each other and work whether they are launched from the repository root or from `notebooks/`.

## Repository structure

```text
.
├── README.md                 # this file
├── PROJECT_PLAN.md           # phase-by-phase checklist
├── requirements.txt          # pinned package versions
├── notebooks/
│   ├── regression.ipynb      # Diabetes: EDA, Part 2 models, Part 4 Exp. A (tree depth), Part 5 interpretation
│   └── classification.ipynb  # Breast cancer: EDA, Part 3 models, Part 4 Exp. B (MLP alpha), Part 5 + final discussion
├── results/
│   ├── figures/              # every figure, saved by the notebooks (PNG, 150 dpi)
│   └── tables/               # every results table, saved by the notebooks (CSV)
├── report/                   # scientific report (PDF)
└── presentation/             # slide deck
```

The project description PDF in `ignore/` is excluded from version control.

### Generated outputs

Each notebook writes its figures and tables to `results/`. Re-running a notebook overwrites them with the same values. Random-forest results can differ only in the last floating-point digits (around 1e-15), because trees are averaged in parallel (`n_jobs=-1`).

| Notebook | Figures (`results/figures/`) | Tables (`results/tables/`) |
|---|---|---|
| regression | `regression_target_distribution`, `regression_correlation_heatmap`, `regression_top_feature_scatter`, `regression_feature_boxplots`, `regression_cv_rmse_comparison`, `regression_linear_coefficients`, `regression_best_model_diagnostics`, `regression_tree_depth_experiment`, `regression_permutation_importance` | `regression_summary_statistics`, `regression_cv_performance`, `regression_test_performance`, `regression_gridsearch_*` (4), `regression_linear_coefficients`, `regression_tree_depth_experiment`, `regression_vif`, `regression_coefficient_stability`, `regression_permutation_importance` |
| classification | `classification_class_distribution`, `classification_top_feature_distributions`, `classification_correlation_heatmap`, `classification_feature_scales`, `classification_logreg_C`, `classification_cv_metrics`, `classification_confusion_matrix_best`, `classification_roc_test`, `classification_mlp_alpha_experiment`, `classification_logreg_coefficients`, `classification_permutation_importance` | `classification_summary_statistics`, `classification_logreg_C`, `classification_cv_performance`, `classification_test_performance`, `classification_gridsearch_*` (4), `classification_mlp_alpha_experiment`, `classification_logreg_coefficients`, `classification_permutation_importance_single`, `classification_permutation_importance_grouped` |

## Methods summary

- **Splitting:** 80 % development / 20 % independent test, `random_state=42`. The classification split is stratified on the class label.
  - Diabetes: 353 development / 89 test.
  - Breast cancer: 455 development / 114 test.
- **Preprocessing:** every data-dependent step is inside a scikit-learn `Pipeline`, so it is re-fitted on the training portion of every fold.
  - All models use `SimpleImputer(median)`; there are no missing values, so it is a safeguard.
  - Linear, logistic and MLP models also use `StandardScaler`.
  - The MLP regressor also standardizes the target, via `TransformedTargetRegressor`.
- **Cross-validation:** shuffled 5-fold `KFold` for regression and 5-fold `StratifiedKFold` for classification, both with `random_state=42`, on development data only.
- **Tuning:** `GridSearchCV`, selecting by RMSE (regression) or ROC AUC (classification). Search spaces are documented in each notebook. A grid was widened whenever its best value fell on the edge, using development data only.
- **Evaluation:**
  - Reported metrics: MSE, RMSE, MAE and R² for regression; accuracy, precision, recall, F1 and ROC AUC for classification.
  - AUC is computed from predicted probabilities, and class predictions use a threshold of 0.5.
  - Every selected configuration is refitted on all development data and evaluated **once** on the test set.
  - The preferred models are chosen from CV results, never from test results.
- **Complexity experiments:**
  - Decision-tree regression with `max_depth` ∈ {1, 2, 3, 4, 5, 7, 10, None}.
  - MLP classification (one hidden layer of 50 units) with `alpha` ∈ {1e-4, 1e-3, 0.01, 0.1, 1}, plus a clearly labelled supplementary range {3, 10, 30, 100}.
  - Both use development data only.
- **Interpretation:**
  - Linear and logistic coefficients, together with VIF and coefficient-stability checks.
  - Permutation importance on held-out CV folds of the development data. For the breast cancer data this is also grouped by nucleus characteristic.

## Reproducibility notes

- `random_state=42` is set for every split, CV splitter and stochastic estimator, and `np.random.seed(42)` is set at the top of each notebook. With the pinned versions, all reported numbers can be reproduced exactly.
- The Diabetes data are loaded with `load_diabetes(scaled=False)`. scikit-learn's default pre-scaled version was standardized using all 442 samples before any split. Using the raw values keeps the predictors in clinical units and puts all scaling inside the pipeline.
- **MLP convergence** is checked explicitly: every notebook cell that fits MLPs counts `ConvergenceWarning`s. None were raised with `max_iter=3000` (regressor) and `max_iter=2000` (classifier), so no optimization changes were needed.
- **Tie-breaking:** in classification, logistic regression and the MLP have identical mean CV AUC. A rule fixed in advance (prefer the simpler model when |ΔAUC| < 0.0005) selects logistic regression as the CV-best classifier.
- Grid-search tables are saved without fit and score timing columns, so re-running a notebook does not change the CSV files.

## Deliverables

| Deliverable | Location | Status |
|---|---|---|
| Regression notebook | `notebooks/regression.ipynb` | done |
| Classification notebook | `notebooks/classification.ipynb` | done |
| Scientific report (PDF, about 5–7 pages) | `report/` | in progress |
| Presentation (4–5 slides, 5 min) | `presentation/` | in progress |
| Reproducibility information | `README.md`, `requirements.txt` | done |

## Data sources

- Efron, B., Hastie, T., Johnstone, I., & Tibshirani, R. (2004). Least angle regression. *Annals of Statistics*, 32(2), 407–499. ([scikit-learn `load_diabetes`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html))
- Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. *Proc. SPIE 1905*, 861–870. ([scikit-learn `load_breast_cancer`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html); [UCI repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic))

Both datasets are used for educational model development only. The models are **not** validated clinical prediction tools.
