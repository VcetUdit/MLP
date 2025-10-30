# Step 0: Import required libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load dataset from local adult.data file
columns = [
    'age','workclass','fnlwgt','education','education-num','marital-status',
    'occupation','relationship','race','sex','capital-gain','capital-loss',
    'hours-per-week','native-country','income'
]

df = pd.read_csv("C:/Users/UDIT/Downloads/adult.data", names=columns, na_values=" ?", skipinitialspace=True)

# Step 2: Handle missing values using most frequent value
imputer = SimpleImputer(strategy='most_frequent')
df[df.columns] = imputer.fit_transform(df)

# Step 3: Encode categorical features using OrdinalEncoder
categorical_cols = df.select_dtypes(include='object').columns.drop('income')
encoder = OrdinalEncoder()
df[categorical_cols] = encoder.fit_transform(df[categorical_cols])

# Step 4: Encode target variable (income) using LabelEncoder
le = LabelEncoder()
df['income'] = le.fit_transform(df['income'])

# Step 5: Split dataset into features (X) and target (y)
X = df.drop('income', axis=1)
y = df['income']

# Step 6: Train-test split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 7: Train Random Forest Classifier
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Step 8: Make predictions
y_pred = rf.predict(X_test)

# Step 9: Evaluate model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')
f1 = f1_score(y_test, y_pred, average='macro')

print("\nModel Performance:")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

# Step 10: Feature Importance (Top 10)
importances = pd.Series(rf.feature_importances_, index=X.columns)
top_features = importances.nlargest(10)

print("\nTop 10 Important Features:")
print(top_features)

# Step 11: Plot Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()