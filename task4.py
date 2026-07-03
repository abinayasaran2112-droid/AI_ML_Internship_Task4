import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("========== Logistic Regression ==========\n")

# Load dataset
df = pd.read_csv("data.csv")

# Display first 5 rows
print("First 5 Rows:")
print(df.head())

# Display dataset information
print("\nDataset Information:")
df.info()

# Display missing values
print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------------
# Step 2: Data Preprocessing
# -----------------------------

# Remove unnecessary columns
df.drop(["id", "Unnamed: 32"], axis=1, inplace=True)

# Convert diagnosis column into numerical values
# M = 1 (Malignant)
# B = 0 (Benign)
df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

# Display first 5 rows after preprocessing
print("\nDataset After Preprocessing:")
print(df.head())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# -----------------------------
# Step 3: Split Dataset & Standardize Features
# -----------------------------

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Features (X)
X = df.drop("diagnosis", axis=1)

# Target (y)
y = df["diagnosis"]

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Standardize the features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Display dataset shapes
print("\nTraining Features Shape:", X_train.shape)
print("Testing Features Shape:", X_test.shape)
print("Training Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)

# -----------------------------
# Step 4: Train Logistic Regression Model
# -----------------------------

from sklearn.linear_model import LogisticRegression

# Create Logistic Regression model
model = LogisticRegression(random_state=42)

# Train the model
model.fit(X_train, y_train)

print("\nLogistic Regression Model Trained Successfully!")

# -----------------------------
# Step 5: Make Predictions & Evaluate
# -----------------------------

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    roc_auc_score
)

# Make predictions
y_pred = model.predict(X_test)

# Predict probabilities for ROC-AUC
y_prob = model.predict_proba(X_test)[:, 1]

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Display Confusion Matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.show()

# Precision
precision = precision_score(y_test, y_pred)
print("\nPrecision:", precision)

# Recall
recall = recall_score(y_test, y_pred)
print("Recall:", recall)

# ROC-AUC Score
roc_auc = roc_auc_score(y_test, y_prob)
print("ROC-AUC Score:", roc_auc)

# -----------------------------
# Step 6: ROC Curve & Sigmoid Function
# -----------------------------

from sklearn.metrics import roc_curve

# Calculate ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

# Plot ROC Curve
plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, color="blue", label=f"ROC Curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], color="red", linestyle="--", label="Random Classifier")

plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(True)
plt.show()

# Explain Sigmoid Function
print("\n========== Sigmoid Function ==========")
print("The Sigmoid Function converts any real value into a probability between 0 and 1.")
print("In Logistic Regression, it is used to classify data into two classes.")
print("If the predicted probability is greater than 0.5, it is classified as Class 1.")
print("Otherwise, it is classified as Class 0.")

print("\n========================================")
print("Task 4 Completed Successfully!")
print("========================================")