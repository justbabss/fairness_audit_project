import pandas as pd
from aif360.datasets import AdultDataset, StandardDataset, BinaryLabelDataset
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import numpy as np

# column names from UCI (original dataset/source)
column_names = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
]

# === Load raw dataset ===
data_path = "adult income dataset/adult.data"
df = pd.read_csv(data_path, names=column_names, sep=",\s*", engine="python")

# Convert income to binary: <=50K = 0, >50K = 1
df['income'] = df['income'].apply(lambda x: 0 if x.strip() == '<=50K' else 1)

# Strip whitespace from categorical columns
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].str.strip()

print("Cleaned sample:")
print(df[['sex', 'race', 'income']].head())

# === Use built-in AdultDataset ===
dataset = AdultDataset()
print("Number of records:", len(dataset.features))
print("Feature names:", dataset.feature_names[:10])
print("First 5 rows of features:\n", dataset.features[:5])
print("Labels (target):", dataset.labels[:5])
print("Protected attribute names:", dataset.protected_attribute_names)

# Fairness metrics for built-in dataset
sex_metric = BinaryLabelDatasetMetric(
    dataset, 
    privileged_groups=[{'sex': 1}], 
    unprivileged_groups=[{'sex': 0}]
)
print("=== Fairness metrics by SEX ===")
print("Statistical Parity Difference:", sex_metric.statistical_parity_difference())
print("Disparate Impact:", sex_metric.disparate_impact())

race_metric = BinaryLabelDatasetMetric(
    dataset, 
    privileged_groups=[{'race': 1}], 
    unprivileged_groups=[{'race': 0}]
)
print("\n=== Fairness metrics by RACE ===")
print("Statistical Parity Difference:", race_metric.statistical_parity_difference())
print("Disparate Impact:", race_metric.disparate_impact())

# === Your custom StandardDataset with encoded df ===
df_encoded = pd.get_dummies(df, drop_first=True)

# Debug check: confirm column names
print("\nEncoded columns sample:", df_encoded.columns[:15].tolist())

# Build StandardDataset
dataset_custom = StandardDataset(
    df_encoded,
    label_name='income',
    favorable_classes=[1],  # >50K
    protected_attribute_names=['sex_Male', 'race_White'],  # must match encoded cols
    privileged_classes=[[1], [1]]
)

print("Custom dataset size:", dataset_custom.features.shape)

# Split train/test
train, test = dataset_custom.split([0.7], shuffle=True)

X_train, y_train = train.features, train.labels.ravel()
X_test, y_test = test.features, test.labels.ravel()

# Train classifier
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

clf = LogisticRegression(max_iter=5000)
clf.fit(X_train, y_train)

# Wrap predictions into AIF360 dataset
test_pred = test.copy()
test_pred.labels = y_pred.reshape(-1, 1)

# Fairness metrics for SEX
sex_metric = ClassificationMetric(
    test,
    test_pred,
    unprivileged_groups=[{'sex_Male': 0}],
    privileged_groups=[{'sex_Male': 1}]
)

print("\n=== Fairness by SEX ===")
print("Disparate Impact:", sex_metric.disparate_impact())
print("Statistical Parity Difference:", sex_metric.statistical_parity_difference())
print("Equal Opportunity Difference:", sex_metric.equal_opportunity_difference())
print("Average Odds Difference:", sex_metric.average_odds_difference())

# Fairness metrics for RACE
race_metric = ClassificationMetric(
    test,
    test_pred,
    unprivileged_groups=[{'race_White': 0}],
    privileged_groups=[{'race_White': 1}]
)

print("\n=== Fairness by RACE ===")
print("Disparate Impact:", race_metric.disparate_impact())
print("Statistical Parity Difference:", race_metric.statistical_parity_difference())
print("Equal Opportunity Difference:", race_metric.equal_opportunity_difference())
print("Average Odds Difference:", race_metric.average_odds_difference())
