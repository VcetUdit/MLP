# Step 0: Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Step 1: Load the dataset (using only adult.data)
column_names = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status", 
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss", 
    "hours_per_week", "native_country", "income"
]
data = pd.read_csv("C:/Users/UDIT/Downloads/adult.data", names=column_names, na_values=' ?', skipinitialspace=True)

# Step 2: Clean the data
# Drop rows with missing values
data.dropna(inplace=True)

# Encode target: 1 if income >50K, else 0
y = (data['income'] == '>50K').astype(int)

# Drop target column from features
X = data.drop('income', axis=1)

# Step 3: Split features into categorical and numerical
cat_features = X.select_dtypes(include=['object']).columns.tolist()
num_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

# Step 4: Create preprocessing pipeline
# StandardScaler for numerical features, OneHotEncoder for categorical features
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
    ]
)

# Step 5: Train-test split (80-20) from adult.data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------
# Step 6: Baseline Random Forest
baseline_rf = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42))
])
baseline_rf.fit(X_train, y_train)
y_pred_baseline = baseline_rf.predict(X_test)

# ----------------------------
# Step 7: Random Forest with PCA (10 components)
pca_rf = Pipeline([
    ('preprocessor', preprocessor),
    ('pca', PCA(n_components=10)),
    ('classifier', RandomForestClassifier(random_state=42))
])
pca_rf.fit(X_train, y_train)
y_pred_pca = pca_rf.predict(X_test)

# ----------------------------
# Step 8: Compute performance metrics
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1 Score']

baseline_metrics = [
    accuracy_score(y_test, y_pred_baseline),
    precision_score(y_test, y_pred_baseline),
    recall_score(y_test, y_pred_baseline),
    f1_score(y_test, y_pred_baseline)
]

pca_metrics = [
    accuracy_score(y_test, y_pred_pca),
    precision_score(y_test, y_pred_pca),
    recall_score(y_test, y_pred_pca),
    f1_score(y_test, y_pred_pca)
]

# ----------------------------
# Step 9: Plot metrics comparison
x = np.arange(len(metrics_names))
width = 0.35

plt.figure(figsize=(10,6))
plt.bar(x - width/2, baseline_metrics, width, label='Baseline RF')
plt.bar(x + width/2, pca_metrics, width, label='RF with PCA')
plt.xticks(x, metrics_names)
plt.ylim(0, 1)
plt.ylabel('Score')
plt.title('Random Forest Performance Comparison: Baseline vs PCA')
plt.legend()

# Annotate bars with metric values
for i in range(len(metrics_names)):
    plt.text(i - width/2, baseline_metrics[i]+0.02, f"{baseline_metrics[i]:.2f}", ha='center')
    plt.text(i + width/2, pca_metrics[i]+0.02, f"{pca_metrics[i]:.2f}", ha='center')

plt.show()