
print("--- Step 1: Loading and Inspecting Data ---")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


try:
    df = pd.read_csv('data.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'data.csv' not found. Please ensure the file is in the correct directory.")
    exit()


print("\n--- Step 2: Data Preprocessing ---")

if 'Unnamed: 32' in df.columns:
    df.drop(['id', 'Unnamed: 32'], axis=1, inplace=True)
else:
    df.drop('id', axis=1, inplace=True)

df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})
print("Data preprocessing complete.")


X = df.drop('diagnosis', axis=1)
y = df['diagnosis']


print("\n--- Step 3: Splitting and Scaling the Data ---")


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
print("Features have been scaled.")


print("\n--- Step 4: Building and Training the Logistic Regression Model ---")

model = LogisticRegression()
model.fit(X_train, y_train)
print("Model training complete.")

print("\n--- Step 5: Evaluating the Model ---")

y_pred = model.predict(X_test)


accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")


cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Benign (0)', 'Malignant (1)'],
            yticklabels=['Benign (0)', 'Malignant (1)'])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()


report = classification_report(y_test, y_pred, target_names=['Benign (0)', 'Malignant (1)'])
print("\nClassification Report:")
print(report)