# -------------------------------
# 1. Import Libraries
# -------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# -------------------------------
# 2. Load Dataset
# -------------------------------
iris = load_iris()

# Create DataFrame
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target
df['species'] = df['target'].apply(lambda x: iris.target_names[x])

print("First 5 rows:\n", df.head())

# -------------------------------
# 3. Basic Analysis
# -------------------------------
print("\nDataset Info:\n")
print(df.info())

print("\nStatistical Summary:\n")
print(df.describe())

# -------------------------------
# 4. Visualization (Matplotlib)
# -------------------------------

# Scatter Plot
plt.figure(figsize=(6,4))
for species in df['species'].unique():
    subset = df[df['species'] == species]
    plt.scatter(subset['sepal length (cm)'],
                subset['sepal width (cm)'],
                label=species)

plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.title("Sepal Length vs Width")
plt.legend()
plt.show()

# Histogram
plt.figure(figsize=(6,4))
plt.hist(df['petal length (cm)'], bins=20, color='green')
plt.title("Petal Length Distribution")
plt.xlabel("Petal Length")
plt.ylabel("Frequency")
plt.show()

# Box Plot
plt.figure(figsize=(6,4))
df.boxplot(column='sepal length (cm)', by='species')
plt.title("Sepal Length by Species")
plt.suptitle("")
plt.show()

# Line Plot (Mean values)
mean_values = df.groupby('species').mean()

plt.figure(figsize=(6,4))
mean_values.plot()
plt.title("Mean Feature Values per Species")
plt.ylabel("Mean Value")
plt.show()

# -------------------------------
# 5. Machine Learning Model
# -------------------------------

# Features & Target
X = df.iloc[:, :-2]
y = df['target']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
print("\nModel Accuracy:", accuracy_score(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
