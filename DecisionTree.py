# Step 0: Import required libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

# Step 1: Load dataset from local file
file_path = "C:/Users/UDIT/Downloads/adult.data"
columns = [
    'age', 'workclass', 'fnlwgt', 'education', 'education-num',
    'marital-status', 'occupation', 'relationship', 'race', 'sex',
    'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income'
]

# Read the CSV file
data = pd.read_csv(file_path, names=columns, na_values=" ?", skipinitialspace=True)

# Step 2: Check for missing values
print("\nMissing values per column:\n", data.isnull().sum())

# Step 3: Drop rows with missing values
data.dropna(inplace=True)

# Step 4: Separate features and target
X = data.drop('income', axis=1)
y = data['income']

# Step 5: Convert categorical features to numeric using one-hot encoding
X = pd.get_dummies(X)

# Step 6: Split dataset into training and testing sets (80-20 split)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 7: Initialize and train Decision Tree Classifier
# Using entropy criterion and max_depth=5 to prevent overfitting
model = DecisionTreeClassifier(criterion='entropy', max_depth=5, random_state=42)
model.fit(X_train, y_train)

# Step 8: Make predictions on the test set
y_pred = model.predict(X_test)

# Step 9: Evaluate model performance
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("\nAccuracy:", round(accuracy, 4))
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", report)

# Step 10: Display feature importance
importances = pd.Series(model.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=False)
print("\nTop 10 Important Features:\n", importances.head(10))

# Step 11: Plot the Decision Tree (neat visualization)
plt.figure(figsize=(25, 12))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=model.classes_,
    filled=True,
    rounded=True,
    fontsize=10
)
plt.title("Decision Tree - Adult Census Income Dataset", fontsize=16)
plt.show()