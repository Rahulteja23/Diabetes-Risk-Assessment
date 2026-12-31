# Diabetes classification on tabular data

How does a simple logistic regression compare with a Bayesian network when both receive exactly the same training data? This classroom experiment uses the 768 observations and eight input features in the included CSV. It has no clinical validation.

## Reproduce the comparison

Use a fresh Python 3.12 environment. From the repository root, run

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python Diabetes.py
```

The script finds `diabetes (1).csv` beside itself. To select a different file with the same schema, pass `--csv path/to/file.csv`. The program prints the results and writes four PNGs to the current directory. The optional classroom input prompt is available with `--interactive`.

## Results

| Model | Training ROC-AUC | Holdout ROC-AUC |
|---|---:|---:|
| Standardized logistic regression | 0.8482 | 0.8350 |
| Discrete Bayesian network | 0.8519 | 0.8026 |

The simpler model scored 0.0324 higher on this holdout. A single split cannot establish whether this difference will persist across samples.

## How the evaluation works

1. A stratified 70/30 split with seed 42 reserves 231 rows for testing, including 81 positive examples. The remaining 537 rows form the training set.
2. Map zero values to missing for glucose, blood pressure, skin thickness, insulin and BMI. Fit the iterative random forest imputer on training features only and apply it unchanged to the test rows. The [regression tests](test_diabetes.py) check which rows and columns reach the imputer.
3. Fit a scaler and logistic regression on the training set. For the Bayesian network, discretize features with fixed cutoffs, add edges by Bayesian information criterion (BIC) and estimate conditional probabilities on training rows.
4. Compare predicted probabilities with held-out labels using ROC-AUC.

## Limitations

The network uses a fixed 15-edge target, which can force additions even when BIC decreases. The imputer reached the ten-iteration cap before the early stopping criterion on the reference run. The warning is visible so a repeat run can be compared fairly. A useful next experiment would vary the imputation method and the edge budget within training folds.

The separate notebook generates descriptive tables. Use [Diabetes.py](Diabetes.py) for the model comparison.

For the optional descriptive tables, install Jupyter with `python -m pip install jupyterlab` and launch `jupyter lab` in the repository root. The notebook summarizes raw rows, including the original zero values.

## Automated checks

[GitHub Actions](.github/workflows/verify.yml) runs the data isolation tests, executes both models with the bundled CSV in a headless environment and checks that all four plots are produced. These checks cover reproducibility. The data and results are intended for coursework only.
