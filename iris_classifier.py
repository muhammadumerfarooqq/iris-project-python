# ============================================================
# Iris Flower Classifier
# Author: Muhammad Umer Farooq
# Roll No: CTGA-021 | NED University
# Description: End-to-end ML pipeline using Scikit-learn
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# ============================================================
# STEP 1 — LOAD DATASET
# ============================================================

iris = load_iris()

# Convert to DataFrame for easy exploration
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = iris.target
df['species_name'] = df['species'].map({
    0: 'Setosa',
    1: 'Versicolor',
    2: 'Virginica'
})

print("=" * 50)
print("IRIS DATASET — FIRST 5 ROWS")
print("=" * 50)
print(df.head())

# ============================================================
# STEP 2 — EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

print("\n" + "=" * 50)
print("DATASET SHAPE")
print("=" * 50)
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("\n" + "=" * 50)
print("BASIC STATISTICS")
print("=" * 50)
print(df.describe())

print("\n" + "=" * 50)
print("MISSING VALUES")
print("=" * 50)
print(df.isnull().sum())

print("\n" + "=" * 50)
print("SPECIES DISTRIBUTION")
print("=" * 50)
print(df['species_name'].value_counts())

# ============================================================
# STEP 3 — VISUALIZATIONS
# ============================================================

# Plot 1 — Species Count Bar Chart
plt.figure(figsize=(8, 5))
df['species_name'].value_counts().plot(kind='bar', color=['steelblue', 'coral', 'mediumseagreen'])
plt.title('Iris Species Distribution', fontsize=14)
plt.xlabel('Species')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('species_distribution.png')
plt.show()
print("Plot 1 saved: species_distribution.png")

# Plot 2 — Sepal Length vs Petal Length Scatter Plot
plt.figure(figsize=(8, 5))
colors = {0: 'steelblue', 1: 'coral', 2: 'mediumseagreen'}
for species_id, group in df.groupby('species'):
    plt.scatter(
        group['sepal length (cm)'],
        group['petal length (cm)'],
        label=iris.target_names[species_id],
        color=colors[species_id],
        alpha=0.7
    )
plt.title('Sepal Length vs Petal Length', fontsize=14)
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend()
plt.tight_layout()
plt.savefig('sepal_vs_petal.png')
plt.show()
print("Plot 2 saved: sepal_vs_petal.png")

# ============================================================
# STEP 4 — PREPARE DATA FOR TRAINING
# ============================================================

X = df[iris.feature_names]   # Features (4 columns)
y = df['species']             # Target (0, 1, 2)

# Split — 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n" + "=" * 50)
print("TRAIN / TEST SPLIT")
print("=" * 50)
print(f"Training samples : {X_train.shape[0]}")
print(f"Testing samples  : {X_test.shape[0]}")

# ============================================================
# STEP 5 — TRAIN MODELS
# ============================================================

# Model 1 — Logistic Regression
lr_model = LogisticRegression(max_iter=200)
lr_model.fit(X_train, y_train)
lr_predictions = lr_model.predict(X_test)
lr_accuracy = accuracy_score(y_test, lr_predictions)

# Model 2 — K-Nearest Neighbors
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train, y_train)
knn_predictions = knn_model.predict(X_test)
knn_accuracy = accuracy_score(y_test, knn_predictions)

# ============================================================
# STEP 6 — EVALUATE RESULTS
# ============================================================

print("\n" + "=" * 50)
print("MODEL RESULTS")
print("=" * 50)
print(f"Logistic Regression Accuracy : {lr_accuracy * 100:.2f}%")
print(f"KNN Accuracy                 : {knn_accuracy * 100:.2f}%")

print("\n" + "=" * 50)
print("CLASSIFICATION REPORT — LOGISTIC REGRESSION")
print("=" * 50)
print(classification_report(y_test, lr_predictions, target_names=iris.target_names))

# ============================================================
# STEP 7 — PREDICT A NEW FLOWER
# ============================================================

print("=" * 50)
print("CUSTOM PREDICTION")
print("=" * 50)

new_flower = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=iris.feature_names)
prediction = lr_model.predict(new_flower)
species_name = iris.target_names[prediction[0]]
print(f"Input features : {new_flower.iloc[0].to_dict()}")
print(f"Predicted species : {species_name}")