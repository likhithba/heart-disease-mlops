"""Generate notebooks/01_exploratory_data_analysis.ipynb.

The observation text (scripts/eda_observations.json) was written by reading the
outputs of an executed run on the real data. Regenerate + execute with:

    python scripts/build_eda_notebook.py notebooks/01_exploratory_data_analysis.ipynb scripts/eda_observations.json
    python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploratory_data_analysis.ipynb
"""

import sys

import nbformat as nbf

OUT = sys.argv[1]
obs = {}
if len(sys.argv) > 2:
    import json

    obs = json.load(open(sys.argv[2]))

nb = nbf.v4.new_notebook()
c = []
md = lambda s: c.append(nbf.v4.new_markdown_cell(s))  # noqa: E731
code = lambda s: c.append(nbf.v4.new_code_cell(s))  # noqa: E731

md("""# 01 - Exploratory Data Analysis: UCI Heart Disease (Cleveland)

**Course:** AIMLCZG523 Machine Learning Operations - BITS Pilani WILP - Assignment 01

**Data source:** UCI Machine Learning Repository, *Heart Disease* (dataset id 45, DOI 10.24432/C52P4X, CC BY 4.0) -
file `processed.cleveland.data` from the official archive `heart+disease.zip`, downloaded by `src/data/download_data.py`.

This notebook only *describes* the data. Cleaning logic lives in `src/data/preprocessing.py` and is imported here so the
notebook and the production pipeline cannot drift apart. Imputation is **not** done here: it is fitted on the training
split inside the model pipeline to avoid leakage.

> Educational analysis only - nothing here is medical advice.""")

code("""import json
import sys
from pathlib import Path

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RAW_CLEVELAND_FILE, TARGET
from src.data.preprocessing import clean, load_raw, missing_summary, validate_raw

FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight"})
PALETTE = {0: "#4C72B0", 1: "#DD8452"}
LABELS = {0: "No disease (num = 0)", 1: "Disease (num > 0)"}
HUE_ORDER = [LABELS[0], LABELS[1]]

def save(fig, name):
    path = FIG_DIR / name
    fig.savefig(path)
    print(f"saved {path.relative_to(ROOT)}")""")

md("## 1. Provenance and loading")
code("""manifest_path = ROOT / "data" / "raw" / "download_manifest.json"
if manifest_path.exists():
    print(json.dumps({k: v for k, v in json.loads(manifest_path.read_text()).items()
                      if k != "extracted_files"}, indent=2))
raw = load_raw(RAW_CLEVELAND_FILE)
validate_raw(raw)   # raises if the file does not match the documented schema
print("Raw shape (rows, columns):", raw.shape)
raw.head()""")

md("## 2. Column descriptions and data types")
code("""descriptions = {
    "age": "Age (years)", "sex": "Sex (1 = male, 0 = female)",
    "cp": "Chest pain type (1 typical angina, 2 atypical angina, 3 non-anginal, 4 asymptomatic)",
    "trestbps": "Resting blood pressure on admission (mm Hg)", "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl (1 = true)",
    "restecg": "Resting ECG (0 normal, 1 ST-T wave abnormality, 2 probable/definite LV hypertrophy)",
    "thalach": "Maximum heart rate achieved", "exang": "Exercise-induced angina (1 = yes)",
    "oldpeak": "ST depression induced by exercise relative to rest",
    "slope": "Slope of peak exercise ST segment (1 up, 2 flat, 3 down)",
    "ca": "Number of major vessels (0-3) coloured by fluoroscopy",
    "thal": "Thallium stress test (3 normal, 6 fixed defect, 7 reversible defect)",
    "num": "Diagnosis of heart disease (angiographic): 0 = <50% narrowing, 1-4 = >50% narrowing",
}
kind = {c: "numeric" for c in NUMERIC_FEATURES} | {c: "categorical" for c in CATEGORICAL_FEATURES} | {"num": "target"}
schema = pd.DataFrame({
    "description": pd.Series(descriptions), "role": pd.Series(kind),
    "dtype (as loaded)": raw.dtypes.astype(str), "n_unique": raw.nunique(),
})
schema""")

md("## 3. Statistical summary")
code("""raw[NUMERIC_FEATURES].describe().T.round(2)""")
code("""raw[CATEGORICAL_FEATURES].astype("Int64").apply(lambda s: s.value_counts(dropna=False)).T.fillna(0).astype(int)""")

md("## 4. Missing values and duplicates")
code("""ms = missing_summary(raw)
print(ms)
print("\\nRows with any missing value:", int(raw.isna().any(axis=1).sum()))
print("Exact duplicate rows:", int(raw.duplicated().sum()))
fig, ax = plt.subplots(figsize=(7, 3.5))
counts = raw.isna().sum()
ax.bar(counts.index, counts.values, color=["#C44E52" if v else "#8C8C8C" for v in counts.values])
ax.set_title("Missing values per column (raw '?' tokens)")
ax.set_xlabel("Column"); ax.set_ylabel("Number of missing values")
ax.tick_params(axis="x", rotation=45)
for i, v in enumerate(counts.values):
    if v: ax.text(i, v + 0.05, str(v), ha="center", va="bottom")
save(fig, "eda_missing_values.png"); plt.show()""")

md("## 5. Target distribution and class balance")
code("""df = clean(raw)
print("Cleaned shape:", df.shape)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
num_counts = raw["num"].value_counts().sort_index()
axes[0].bar(num_counts.index.astype(str), num_counts.values, color="#55A868", edgecolor="black")
axes[0].set_title("Original target 'num' (0 = no disease, 1-4 = disease severity)")
axes[0].set_xlabel("num"); axes[0].set_ylabel("Number of patients")
for i, v in enumerate(num_counts.values): axes[0].text(i, v + 1, str(v), ha="center")
bin_counts = df[TARGET].value_counts().sort_index()
bars = axes[1].bar([LABELS[k] for k in bin_counts.index], bin_counts.values,
                   color=[PALETTE[k] for k in bin_counts.index], edgecolor="black")
axes[1].set_title("Binary target used for modelling")
axes[1].set_xlabel("Class"); axes[1].set_ylabel("Number of patients")
for b, v in zip(bars, bin_counts.values):
    axes[1].text(b.get_x() + b.get_width() / 2, v + 1, f"{v} ({v / len(df):.1%})", ha="center")
fig.tight_layout(); save(fig, "eda_target_distribution.png"); plt.show()
print(num_counts.to_dict()); print(bin_counts.to_dict())
print("Imbalance ratio (majority / minority):", round(bin_counts.max() / bin_counts.min(), 3))""")

md("## 6. Numeric feature distributions (histograms by class)")
code("""fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.ravel(), NUMERIC_FEATURES):
    for k in (0, 1):
        sns.histplot(df.loc[df[TARGET] == k, col].dropna(), ax=ax, color=PALETTE[k], label=LABELS[k],
                     kde=col != "ca", stat="density", alpha=0.45, discrete=col == "ca")
    ax.set_title(f"Distribution of {col}"); ax.set_xlabel(descriptions[col]); ax.set_ylabel("Density")
    ax.legend(fontsize=8)
fig.suptitle("Numeric features by diagnosis class", fontsize=14)
fig.tight_layout(); save(fig, "eda_histograms.png"); plt.show()
df.groupby(TARGET)[NUMERIC_FEATURES].agg(["mean", "median"]).round(2).T""")

md("## 7. Boxplots (spread and outliers by class)")
code("""fig, axes = plt.subplots(2, 3, figsize=(15, 8))
plot_df = df.assign(diagnosis=df[TARGET].map(LABELS))
for ax, col in zip(axes.ravel(), NUMERIC_FEATURES):
    sns.boxplot(data=plot_df, x="diagnosis", y=col, hue="diagnosis", ax=ax, legend=False,
                order=HUE_ORDER, hue_order=HUE_ORDER,
                palette={LABELS[k]: PALETTE[k] for k in (0, 1)})
    ax.set_title(f"{col} by diagnosis"); ax.set_xlabel("Diagnosis class"); ax.set_ylabel(descriptions[col])
fig.suptitle("Boxplots of numeric features", fontsize=14)
fig.tight_layout(); save(fig, "eda_boxplots.png"); plt.show()

def iqr_outliers(s):
    q1, q3 = s.quantile([0.25, 0.75]); iqr = q3 - q1
    return int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
pd.Series({c: iqr_outliers(df[c].dropna()) for c in NUMERIC_FEATURES}, name="IQR outliers")""")

md("## 8. Correlation heatmap")
code("""corr = df.astype(float).corr(method="pearson")
fig, ax = plt.subplots(figsize=(11, 9))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, center=0,
            square=True, linewidths=0.5, cbar_kws={"label": "Pearson correlation"}, ax=ax)
ax.set_title("Correlation matrix (features and binary target)")
ax.set_xlabel("Feature"); ax.set_ylabel("Feature")
save(fig, "eda_correlation_heatmap.png"); plt.show()
corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).round(3)""")

md("## 9. Categorical features vs target")
code("""cat_plot = ["sex", "cp", "exang", "slope", "thal", "ca", "fbs", "restecg"]
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for ax, col in zip(axes.ravel(), cat_plot):
    rate = df.groupby(col)[TARGET].agg(["mean", "size"]).reset_index()
    sns.countplot(data=plot_df.assign(**{col: plot_df[col].astype("Int64")}), x=col, hue="diagnosis",
                  hue_order=HUE_ORDER, ax=ax,
                  palette={LABELS[k]: PALETTE[k] for k in (0, 1)})
    ax.set_title(f"{col}: counts by diagnosis"); ax.set_xlabel(col); ax.set_ylabel("Number of patients")
    ax.legend(fontsize=7, title=None)
fig.suptitle("Categorical features by diagnosis class", fontsize=14)
fig.tight_layout(); save(fig, "eda_categorical_vs_target.png"); plt.show()
rates = {col: df.groupby(col)[TARGET].mean().round(2).to_dict() for col in cat_plot}
pd.DataFrame({"disease rate by category": rates}).T""")

md("## 10. Feature relationships")
code("""fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
sns.scatterplot(data=plot_df, x="age", y="thalach", hue="diagnosis", hue_order=HUE_ORDER, ax=axes[0], alpha=0.75,
                palette={LABELS[k]: PALETTE[k] for k in (0, 1)})
axes[0].set_title("Max heart rate vs age"); axes[0].set_xlabel("Age (years)"); axes[0].set_ylabel("Max heart rate (thalach)")
sns.scatterplot(data=plot_df, x="oldpeak", y="thalach", hue="diagnosis", hue_order=HUE_ORDER, ax=axes[1], alpha=0.75,
                palette={LABELS[k]: PALETTE[k] for k in (0, 1)})
axes[1].set_title("Max heart rate vs ST depression"); axes[1].set_xlabel("ST depression (oldpeak)"); axes[1].set_ylabel("Max heart rate (thalach)")
for ax in axes: ax.legend(title="Diagnosis")
fig.tight_layout(); save(fig, "eda_feature_relationships.png"); plt.show()
print("corr(age, thalach) =", round(df["age"].corr(df["thalach"]), 3))
print("corr(oldpeak, thalach) =", round(df["oldpeak"].corr(df["thalach"]), 3))""")

code("""g = sns.pairplot(plot_df[["age", "trestbps", "chol", "thalach", "oldpeak", "diagnosis"]], hue="diagnosis", hue_order=HUE_ORDER,
                 palette={LABELS[k]: PALETTE[k] for k in (0, 1)}, plot_kws={"alpha": 0.6, "s": 18},
                 diag_kind="kde", height=2.1)
g.figure.suptitle("Pairwise relationships of continuous features", y=1.02)
save(g.figure, "eda_pairplot.png"); plt.show()""")

md("## 11. Observations and conclusions")
md(obs.get("observations", "_Observations are written after executing the notebook on the real data._"))

nb["cells"] = c
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, OUT)
print("wrote", OUT)
