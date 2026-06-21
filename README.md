\# Iris Flower Classifier



End-to-end Machine Learning pipeline built with Python and Scikit-learn that classifies iris flowers into three species — Setosa, Versicolor, and Virginica — based on sepal and petal measurements.



\## Overview

This project demonstrates a complete ML workflow: data loading, exploratory data analysis (EDA), visualization, model training, evaluation, and prediction on new data.



\## Tech Stack

\- Python 3.11

\- NumPy

\- Pandas

\- Matplotlib

\- Scikit-learn



\## Dataset

The classic Iris dataset (150 samples, 4 features, 3 classes) loaded directly from `sklearn.datasets`.



\## Workflow

1\. \*\*Data Loading\*\* — Load Iris dataset and convert to Pandas DataFrame

2\. \*\*EDA\*\* — Explore shape, statistics, missing values, and class distribution

3\. \*\*Visualization\*\* — Species distribution bar chart and Sepal vs Petal scatter plot

4\. \*\*Preprocessing\*\* — 80/20 train-test split

5\. \*\*Model Training\*\* — Logistic Regression and K-Nearest Neighbors (KNN)

6\. \*\*Evaluation\*\* — Accuracy score and classification report

7\. \*\*Prediction\*\* — Classify a new, unseen flower sample



\## Results

| Model | Accuracy |

|---|---|

| Logistic Regression | 100% |

| K-Nearest Neighbors (k=5) | 100% |



\## Visualizations



\### Species Distribution

!\[Species Distribution](species\_distribution.png)



\### Sepal Length vs Petal Length

!\[Sepal vs Petal](sepal\_vs\_petal.png)



\## How to Run

```bash

pip install numpy pandas matplotlib scikit-learn

python iris\_classifier.py

```



\## Author

Muhammad Umer Farooq

BS Computer Science \& IT — NED University of Engineering \& Technology

