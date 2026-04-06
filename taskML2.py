import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

# 1) Load Dataset

data = load_iris()
df = pd.DataFrame(data.data, columns=data.feature_names)

df['Species'] = data.target.astype(str)

print("Original Data:\n")
print(df.head())

# 2) Select categorical column

cat_col = 'Species'
col_index = df.columns.get_loc(cat_col)

# 3) Apply One-Hot Encoding

encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
encoded_data = encoder.fit_transform(df[[cat_col]])

encoded_cols = encoder.get_feature_names_out([cat_col])
encoded_df = pd.DataFrame(encoded_data, columns=encoded_cols)

# 4) Remove original column

df.drop(columns=[cat_col], inplace=True)

# 5) Insert encoded columns in same position

for i, col in enumerate(encoded_cols):
    df.insert(col_index + i, col, encoded_df[col])

print("\nAfter Encoding:\n")
print(df.head())

# 6) Add Missing Values (for testing)

df.iloc[0, 0] = np.nan
df.iloc[10, 2] = np.nan
df.iloc[20, 3] = np.nan


# 7) Missing Values Analysis

print("\nMissing Values Count:\n")
print(df.isnull().sum())

missing_percentage = (df.isnull().sum() / len(df)) * 100
print("\nMissing Percentage (%):\n")
print(missing_percentage)

# 8) Decide Imputation Strategy

max_missing = missing_percentage.max()

if max_missing < 5:
    strategy = 'mean'
elif max_missing < 20:
    strategy = 'median'
else:
    strategy = 'most_frequent'

print(f"\nChosen Imputation Strategy: {strategy}")

# 9) Apply Imputation
num_cols = df.select_dtypes(include=np.number).columns

imputer = SimpleImputer(strategy=strategy)
df[num_cols] = imputer.fit_transform(df[num_cols])

print("\nAfter Imputation:\n")
print(df.head())