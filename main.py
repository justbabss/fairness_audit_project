import pandas as pd

# column names from UCI (original dataset/source)
column_names = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
]

# Loading the dataset
data_path = "adult income dataset/adult.data"
df = pd.read_csv(data_path, names=column_names, sep=",\s*", engine="python")

# Show the first few rows
print(df.head())

# Convert income to binary: <=50K = 0, >50K = 1
df['income'] = df['income'].apply(lambda x: 0 if x.strip() == '<=50K' else 1)

# Strip whitespace from categorical columns (important!)
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].str.strip()

# Check the cleaned output
print("Cleaned sample:")
print(df[['sex', 'race', 'income']].head())

from aif360.datasets import AdultDataset

# Load the dataset
dataset = AdultDataset()

# Print number of instances and some data
print("Number of records:", len(dataset.features))
print("Feature names:", dataset.feature_names)
print("First 5 rows of features:\n", dataset.features[:5])
print("Labels (target):", dataset.labels[:5])


