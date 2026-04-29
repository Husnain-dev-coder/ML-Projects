import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns


# df = pd.DataFrame({
#     'Name':       ['Ahmed', 'Sara', 'Ali', 'Zara', 'Omar'],
#     'Age':        [25, 30, 28, 35, 22],
#     'Salary':     [50000, 75000, 62000, 90000, 45000],
#     'Department': ['Eng', 'Marketing', 'Eng', 'Management', 'Eng'],
#     'Passed':     [True, True, True, True, False]
# })


# Line plot
# plt.plot([1, 2, 3, 4], [10, 20, 15, 25])
# plt.title('My Plot')
# plt.xlabel('X axis')
# plt.ylabel('Y axis')
# plt.show()

# Bar chart — category counts
# df['Department'].value_counts().plot(kind='bar')
# plt.show()




# ── Load real dataset ──
from sklearn.datasets import load_iris
iris=load_iris()

df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target

print("=" * 50)
print("STEP 1 — Basic Info")
print("=" * 50)
# print(f"Shape: {df.shape}")
# print(f"\nFirst 5 rows:\n{df.head()}")
# print(f"\nData types:\n{df.dtypes}")

print("\n" + "=" * 50)
print("STEP 2 — Missing Values Check")
print("=" * 50)
print(df.isnull().sum())
print(df.describe())


print("\n" + "=" * 50)
print("STEP 4 — Class Distribution")
print("=" * 50)
print(df['species'].value_counts())
