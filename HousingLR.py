import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("C:/Users/UDIT/Downloads/HousingData.csv")

df = df.dropna()
print(df.isnull().sum())

plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

X = df.drop("MEDV", axis=1)  # Independent features
y = df["MEDV"]               # Dependent variable

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

lr = LinearRegression()  # Create a Linear Regression object
lr.fit(X_train, y_train)  # Train the model on training data

y_pred = lr.predict(X_test)

mse = mean_squared_error(y_test, y_pred)   # Mean Squared Error
rmse = np.sqrt(mse)                        # Root Mean Squared Error
r2 = r2_score(y_test, y_pred)              # R² Score (model accuracy)
print("MSE:", mse)
print("RMSE:", rmse)
print("R² Score:", r2)

plt.scatter(y_test, y_pred, color="blue")
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color="red")
plt.xlabel("Actual MEDV")
plt.ylabel("Predicted MEDV")
plt.title("Actual vs Predicted")
plt.show()

residuals = y_test - y_pred
sns.histplot(residuals, kde=True, color="purple")
plt.title("Residuals Distribution")
plt.show()

X_rm = df[["RM"]]
y_medv = df["MEDV"]

model = LinearRegression()
model.fit(X_rm, y_medv)

y_line = model.predict(X_rm)