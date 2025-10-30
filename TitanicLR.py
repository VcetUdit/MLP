# Step 0: Import required libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 1: Load the Titanic dataset
data = pd.read_csv("C:/Users/UDIT/Downloads/titaniccleaned.csv")

# Step 2: Check missing values
print("\nMissing values:\n", data.isnull().sum())

# Step 3: Fill missing values
data.fillna({
    'Age': data['Age'].median(),
    'Embarked': data['Embarked'].mode()[0],
    'Fare': data['Fare'].median()
}, inplace=True)

# Step 4: Drop unnecessary columns
data.drop(columns=['Cabin', 'Ticket', 'Name', 'PassengerId'], inplace=True)

# Step 5: Encode categorical variables
data['Sex'] = data['Sex'].map({'male': 0, 'female': 1})
data['Embarked'] = data['Embarked'].map({'C': 0, 'Q': 1, 'S': 2})

# Step 5.1: Display Correlation Heatmap BEFORE training
plt.figure(figsize=(8,5))
sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap (Titanic Dataset)")
plt.show()

# Step 6: Define features (X) and target (y)
X = data.drop(columns=['Survived'])
y = data['Survived']

# Step 7: Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 8: Train Logistic Regression Model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Step 9: Predictions
y_pred = model.predict(X_test)

# Step 10: Evaluation
acc = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", round(acc, 4))

print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Step 11: Feature importance
coeff_df = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_[0]
}).sort_values(by='Coefficient', ascending=False)
coeff_df['Coefficient'] = coeff_df['Coefficient'].round(3)

print("\nFeature impact on survival (positive = more likely to survive):\n")
print(coeff_df.to_string(index=False))

# Step 12: Confusion Matrix Heatmap
plt.figure(figsize=(5,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
