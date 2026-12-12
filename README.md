# General Property Predictor 6d2: learning guide

This guide explains how to train property-prediction models, read their results,
and understand what the explanations do and do not mean. It is intended for
researchers and students who have a numerical dataset and want to learn from it.
For the full technical reference, see the [6d2 manual](MANUAL.md).

## 1. What does the app do?

Imagine a table in which each row is an experiment. You know the temperature and
particle loading, and you measured thermal conductivity and specific heat. The
app learns relationships between the **inputs** (temperature and loading) and
the **targets** (the measured properties). It trains a separate set of
14 regression models for each target, compares them, and predicts values for
new input conditions.

An input is also called a *feature* or independent variable. A target is also
called an *output* or dependent variable. A regression model predicts a number;
it does not classify observations into categories.

**Important:** these are learned associations, not proof of causation or a
replacement for experimental validation.

## 2. Run the app

The project needs Python 3.10 or newer. From a terminal opened in the `6d2`
folder, run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run 6d2.py
```

If you do not already have the local environment, create it and install the
dependencies first:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run 6d2.py
```

Open the address printed in the terminal, usually `http://localhost:8501`.
Stop the app with **Ctrl+C**. To run it alongside another app already using
port 8501, add `--server.port 8502` and open `http://localhost:8502`.

On macOS or Linux, create the environment with `python3 -m venv .venv`, then
use `./.venv/bin/python -m pip install -r requirements.txt` and
`./.venv/bin/python -m streamlit run 6d2.py`.

For Streamlit Community Cloud, deploy this repository as a separate app and
select `6d2.py` as the main file. This does not replace a separately deployed
6d1 app.

## 3. Prepare the data

- Upload a CSV, XLSX, or XLSM file with column names in the first row and one
  observation per row. For Excel files, select the worksheet.
- Choose numeric columns as inputs and targets. Text that cannot be converted
  to numbers is treated as missing; entirely nonnumeric columns are excluded.
- The app removes rows with missing or infinite values in **any selected**
  input or target. It requires at least 10 complete rows, but more observations
  are needed for meaningful evaluation.
- Do not select the same column as both an input and a target. Avoid using
  variables that would not be available when making a new prediction, or that
  directly reveal the target: this is called **data leakage**.
- Use consistent units throughout the dataset and when entering new inputs.
  The app does not infer or convert your units.

### A small practice dataset

Save the following as `practice.csv`. These are **invented numbers**, not
physical measurements; they are only for learning the interface.

```csv
temp,loading,thcond,spheat
20,0,0.60,4180
20,1,0.62,4100
20,2,0.64,4020
25,0,0.61,4190
25,1,0.63,4110
25,2,0.65,4030
30,0,0.62,4200
30,1,0.64,4120
30,2,0.66,4040
35,0,0.63,4210
35,1,0.65,4130
35,2,0.67,4050
```

1. Upload the file and select `temp` and `loading` as **Input variables**.
2. Select both `thcond` and `spheat` as **Target variables to predict**.
   The default is only the last numeric column, so change the selections
   explicitly. Inputs and targets must not overlap.
3. Click **Train Models**. Open **Feature Analysis** and find both targets in
   the correlation overview. Then explore **Model Comparison** and **Predict**.

With only 12 rows, the test set contains just three observations. Scores and
importance rankings will be unstable; do not treat them as scientific results.
Use real data and substantially more observations for actual research.

## 4. How training and testing work

The app drops incomplete selected rows, then randomly splits the remaining rows:
80% for **training** and 20% for **testing**, with a fixed random seed of 42.
All targets and models use the same split. Each of the 14 models is fitted
independently for each target.

- **Train data** are used to fit each model.
- **Test data** are held out during fitting and used to assess predictions.
- **All-data metrics** combine train and test predictions. They are usually
  optimistic because training rows were seen during fitting.

The app uses one random split and fixed model settings: it does not perform
cross-validation or hyperparameter tuning. Comparing many models and repeatedly
making choices using the same test set can also make the reported best score
optimistic. For a stronger assessment, use cross-validation for model selection
and evaluate the final choice on a separate, untouched dataset. If data are
grouped, repeated over time, or contain related measurements, a random row
split can leak information; use an appropriate grouped or time-based evaluation
outside this app.

## 5. The 14 models

| Model | Main idea |
|---|---|
| Linear Regression | Fits a straight-line relationship between inputs and target. |
| Polynomial Regression deg2 | Adds squared inputs and pairwise interactions to model curvature. |
| Ridge Regression | Linear regression with an L2 penalty on coefficients. |
| Lasso Regression | Uses an L1 penalty; some coefficients can become zero. |
| Elastic Net | Combines L1 and L2 penalties. |
| KNN | Predicts from nearby training examples. |
| SVR (RBF) | Uses a nonlinear kernel to learn a smooth relationship. |
| Neural Network | Learns nonlinear relationships through layers of connected units. |
| Random Forest | Averages predictions from multiple trees. |
| Extra Trees | Averages trees with more-random split choices. |
| Gradient Boosting | Builds trees sequentially to improve predictions. |
| XGBoost | An optimized gradient-boosted tree implementation. |
| CatBoost | Another gradient-boosted tree implementation. |
| HistGradientBoosting | A gradient-boosting method that uses binned input values. |

These are different ways to approximate relationships, not guarantees that a
particular model will work best. Lasso, Elastic Net, SVR and the neural network
standardize their inputs and targets internally. KNN and Ridge use raw inputs,
so input scale can affect their results. See the [manual](MANUAL.md) for the
specific settings.

## 6. Compare predictions and errors

Open **Model Comparison** to see a table and chart of test results for each
target. In an individual model tab, compare its test and all-data metrics,
then expand **How this model works** for configured settings, actual fitting
statistics by target, and a conceptual flow diagram.

| Metric | What it tells you |
|---|---|
| **R²** | 1 is perfect. A negative test R² means predictions are worse, by squared error, than using the test values' mean as a constant reference. Higher is better. |
| **MAE** | Mean absolute prediction error, in the target's units. Lower is better. |
| **RMSE** | Root mean squared error, also in target units. It penalizes large errors more than MAE. Lower is better. |
| **MAPE (%)** | Mean absolute percentage error; rows with an actual value of zero are excluded. Values close to zero can make it misleading. |
| **AAD (%)** | In this app, the same calculation as MAPE. |
| **MAE% of Mean** | MAE divided by the mean actual target value, multiplied by 100. It is undefined when that mean is zero and can be misleading near zero. |

For example, if actual values are 10 and 20 and predictions are 12 and 17,
the absolute errors are 2 and 3, so MAE is 2.5 in the target's units. Compare
errors with the precision required for your application, not just with other
models.

### Reading a parity plot

The horizontal axis is the actual value; the vertical axis is the prediction.
The red dashed line represents perfect predictions. Points above it are
overpredictions; points below are underpredictions. The first plot shows test
data. The second shows training points in **blue** and test points in **orange**.
A much tighter training cloud than test cloud may indicate overfitting. Look
also for patterns, such as errors that grow with the target value.

## 7. Learn from Feature Analysis

The opening Pearson and Spearman heatmaps show **all selected targets** as
rows and inputs as columns. The remaining plots are grouped by analysis type,
with results for each target.

### Correlation and association

- **Pearson** measures linear association. A value near 1 or -1 indicates a
  strong positive or negative linear relationship; near zero means little
  *linear* association.
- **Spearman** and **Kendall** use ranks to measure monotonic association,
  which need not be linear.
- **Distance correlation** measures dependence, including nonlinear patterns.
  **Mutual information** is another dependence measure and has no fixed upper
  bound. Estimated values, especially with few observations, can be noisy.
- The input correlation heatmap and **VIF** help reveal related inputs.
  Large VIF values suggest multicollinearity, which can make individual
  coefficients and importance measures unstable.

Correlation is not causation. A near-zero Pearson value does not rule out a
nonlinear relationship. A strong association may be driven by a third factor.

### Feature importance

- **Permutation importance** measures how much test R² changes when an input
  is shuffled. A large positive drop suggests the model relies on that input
  for prediction; a negative value can occur when shuffling improves the score.
- **Consensus importance** averages normalized, nonnegative permutation scores
  across models. It is a summary, not proof that every model uses a feature.
- **Tree importances** describe how the fitted tree models use inputs; compare
  them with permutation results rather than treating either as definitive.
- **Standardized coefficients** help compare the direction and relative size
  of effects in linear-type models.

Correlated inputs may share or mask importance, and a poor model's importance
is not a reliable explanation of the underlying process.

### SHAP values

Choose a model to explain for each target. The default is the model with the
highest test R²; you can also choose **Best tree model (test R²)**. Select
**Full dataset** or **Test set** as the rows to explain. Tree models are sampled
to at most 300 rows; model-agnostic explanations to at most 60 rows. Linear and
Ridge explanations use all rows in the selected set.

SHAP assigns input contributions relative to a model-dependent baseline. A
positive contribution pushes a prediction up relative to that baseline; a
negative contribution pushes it down.

- **Bar:** average absolute contribution, an overall ranking.
- **Beeswarm:** distribution of contributions across rows, colored by input value.
- **Dependence:** a selected input's SHAP contribution versus its value.
- **Waterfall:** contributions for one selected row of the explained sample.

To reproduce the *style* of 6d1's analysis, choose **Best tree model (test R²)**
and **Test set**. 6d2 has an additional tree model and sampling limits, so the
results need not be identical.

### Partial dependence

For the selected model, each curve changes one input across its observed range
and averages the predictions while retaining the other inputs from the data.
It shows the model's average response, not a causal effect. Correlated inputs
can create unrealistic combinations during this calculation.

## 8. Predict new conditions

In **Predict**, enter one value per input and click **Predict**. The resulting
table contains predictions from every model for every selected target. The
default values are input medians from the usable data.

Keep the input units consistent with training and prefer conditions represented
in the dataset. Predictions outside the observed range are extrapolations and
may be unreliable. Even inside the range, verify important predictions against
independent measurements.

## 9. Project files and further reading

- [6d2.py](6d2.py): Streamlit interface, model setup and workflow.
- [model_guide_utils.py](model_guide_utils.py): per-model explanations,
  configured settings, fitted training statistics and conceptual flow diagrams.
- [analysis_utils.py](analysis_utils.py): association, importance and
  partial-dependence calculations.
- [plot_utils.py](plot_utils.py): combined correlation and parity plots.
- [data_utils.py](data_utils.py) and [metrics_utils.py](metrics_utils.py):
  data preparation and evaluation metrics.
- [requirements.txt](requirements.txt): required Python packages.
- [MANUAL.md](MANUAL.md): detailed methods, example datasets and troubleshooting.

Each project folder has its own files and Python environment. The example
datasets in the separate `other` folder are optional; the app asks you to
upload your own data.
