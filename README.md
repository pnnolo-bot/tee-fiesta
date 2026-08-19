[main.py](https://github.com/user-attachments/files/31214033/main.py)
# tee-fiesta# CREDIT RISK PREDICTION SYSTEM USING MACHINE LEARNING

## IMPORT LIBRARIES


# Data handling
import pandas as pd
import numpy as np

# Visualisation
import matplotlib.pyplot as plt
import seaborn as sns

# Preprocessing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# PCA
from sklearn.decomposition import PCA

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

# Evaluation
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.metrics import f1_score, confusion_matrix, classification_report

# Hyperparameter tuning
from sklearn.model_selection import GridSearchCV


# DATA ACQUISITION AND UNDERSTANDING

## Load Dataset


df = pd.read_csv("german_credit_data.csv")

print(df.head())


## Dataset Shape


print("Dataset Shape:")
print(df.shape)


## Dataset Columns


print("Columns:")
print(df.columns)

## Dataset Information


print(df.info())

## Statistical Summary

print(df.describe())

## Missing Values


print("Missing Values:")
print(df.isnull().sum())


# XPLORATORY DATA ANALYSIS (EDA)

## 1. Target Variable Distribution


plt.figure(figsize=(6,4))
sns.countplot(x='Risk', data=df)
plt.title("Target Variable Distribution")
plt.show()

# The graph shows the number of high-risk and low-risk customers.


## 2. Correlation Heatmap


plt.figure(figsize=(10,8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()


# The heatmap shows relationships between numerical variables.


## 3. Boxplots for Outliers


plt.figure(figsize=(8,5))
sns.boxplot(x=df['Credit amount'])
plt.title("Boxplot of Credit Amount")
plt.show()


# Extreme values indicate possible outliers.


## Histograms of Numerical Features


df[['Age', 'Credit amount', 'Duration']].hist(figsize=(10,6))
plt.tight_layout()
plt.show()


# Histograms show the distribution of numerical features.


# DATA CLEANING AND PREPROCESSING

## Handle Missing Values


# Fill missing categorical values with mode
for col in df.select_dtypes(include='object').columns:
    df[col].fillna(df[col].mode()[0], inplace=True)

# Fill missing numerical values with median
for col in df.select_dtypes(include=np.number).columns:
    df[col].fillna(df[col].median(), inplace=True)


## Remove Duplicates


df.drop_duplicates(inplace=True)
print("Duplicates Removed")


## Treat Outliers


Q1 = df['Credit amount'].quantile(0.25)
Q3 = df['Credit amount'].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df = df[(df['Credit amount'] >= lower) & (df['Credit amount'] <= upper)]


## Categorical Variables

encoder = LabelEncoder()

for col in df.select_dtypes(include='object').columns:
    df[col] = encoder.fit_transform(df[col])


## Feature and Target Variables


X = df.drop('Risk', axis=1)
y = df['Risk']

## Feature Scaling


scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

### Feature Scaling Necessity


# Feature scaling ensures all variables contribute equally
# to the model. Algorithms like KNN and PCA are sensitive
# to feature magnitude.


## Train Test Split


X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)


# PRINCIPAL COMPONENT ANALYSIS (PCA)

## Apply PCA


pca = PCA()

X_pca = pca.fit_transform(X_scaled)


## Explained Variance Ratio


print(pca.explained_variance_ratio_)


## Cumulative Variance Plot


plt.figure(figsize=(8,5))

plt.plot(np.cumsum(pca.explained_variance_ratio_))

plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA Explained Variance")

plt.show()

## Select Components (95% Variance)


pca = PCA(n_components=0.95)

X_pca = pca.fit_transform(X_scaled)

print("Number of Components Selected:")
print(pca.n_components_)


## PCA Train-Test Split


X_train_pca, X_test_pca, y_train_pca, y_test_pca = train_test_split(
    X_pca,
    y,
    test_size=0.2,
    random_state=42
)


# PART E: MODEL DEVELOPMENT

# 1. LOGISTIC REGRESSION

lr = LogisticRegression()

lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)


## Evaluation


print("LOGISTIC REGRESSION")

print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print("Precision:", precision_score(y_test, y_pred_lr))
print("Recall:", recall_score(y_test, y_pred_lr))
print("F1 Score:", f1_score(y_test, y_pred_lr))

print(confusion_matrix(y_test, y_pred_lr))

print(classification_report(y_test, y_pred_lr))


# 2. K-NEAREST NEIGHBOURS


knn = KNeighborsClassifier()

knn.fit(X_train, y_train)

y_pred_knn = knn.predict(X_test)


## Evaluation


print("KNN")

print("Accuracy:", accuracy_score(y_test, y_pred_knn))
print("Precision:", precision_score(y_test, y_pred_knn))
print("Recall:", recall_score(y_test, y_pred_knn))
print("F1 Score:", f1_score(y_test, y_pred_knn))

print(confusion_matrix(y_test, y_pred_knn))

print(classification_report(y_test, y_pred_knn))


# 3. DECISION TREE CLASSIFIER


dt = DecisionTreeClassifier(random_state=42)

dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)

## Evaluation


print("DECISION TREE")

print("Accuracy:", accuracy_score(y_test, y_pred_dt))
print("Precision:", precision_score(y_test, y_pred_dt))
print("Recall:", recall_score(y_test, y_pred_dt))
print("F1 Score:", f1_score(y_test, y_pred_dt))

print(confusion_matrix(y_test, y_pred_dt))

print(classification_report(y_test, y_pred_dt))

# MODELS USING PCA DATA

## Logistic Regression with PCA

lr.fit(X_train_pca, y_train_pca)

y_pred_pca_lr = lr.predict(X_test_pca)

print("PCA Logistic Regression Accuracy:",
      accuracy_score(y_test_pca, y_pred_pca_lr))


## KNN with PCA


knn.fit(X_train_pca, y_train_pca)

y_pred_pca_knn = knn.predict(X_test_pca)

print("PCA KNN Accuracy:",
      accuracy_score(y_test_pca, y_pred_pca_knn))


## Decision Tree with PCA


dt.fit(X_train_pca, y_train_pca)

y_pred_pca_dt = dt.predict(X_test_pca)

print("PCA Decision Tree Accuracy:",
      accuracy_score(y_test_pca, y_pred_pca_dt))


#MODEL OPTIMISATION

## Hyperparameter Tuning using GridSearchCV

param_grid = {
    'max_depth': [3,5,7,10],
    'min_samples_split': [2,5,10]
}

grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='accuracy'
)

grid.fit(X_train, y_train)

print("Best Parameters:")
print(grid.best_params_)


## Best Model


best_model = grid.best_estimator_

y_pred_best = best_model.predict(X_test)

print("Optimised Accuracy:",
      accuracy_score(y_test, y_pred_best))

## Bias and Variance Explanation

# Before tuning:
# Model may underfit or overfit.

# After tuning:
# Better balance between bias and variance improves
# generalisation performance.
