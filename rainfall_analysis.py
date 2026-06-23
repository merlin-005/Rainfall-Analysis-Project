import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# -------------------------
# STEP 1: LOAD DATASET
# -------------------------
data = pd.read_csv("rainfall in india 1901-2015.csv")

print("FIRST 5 ROWS")
print(data.head())

print("\nDATA INFO")
print(data.info())

print("\nMISSING VALUES")
print(data.isnull().sum())

# -------------------------
# STEP 2: CLEAN DATA
# -------------------------
data = data.dropna()

print("\nDATA AFTER CLEANING:", data.shape)

# -------------------------
# STEP 3: TREND GRAPH
# -------------------------
yearly_rainfall = data.groupby('YEAR')['ANNUAL'].mean()

plt.figure()
plt.plot(yearly_rainfall)
plt.title("Year vs Rainfall Trend")
plt.xlabel("Year")
plt.ylabel("Rainfall")

plt.savefig("trend.png")   # SAVE IMAGE
plt.show()

# -------------------------
# STEP 4: CORRELATION HEATMAP
# -------------------------
correlation = data.corr(numeric_only=True)

plt.figure(figsize=(14,10))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    linewidths=0.5,
    annot_kws={"size": 9, "weight": "bold", "color": "black"}
)

plt.title("Correlation Heatmap")

plt.savefig("heatmap.png")   # SAVE IMAGE
plt.show()

# -------------------------
# STEP 5: MACHINE LEARNING MODEL
# -------------------------
X = data[['YEAR']]
y = data['ANNUAL']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("\nR2 SCORE:", r2_score(y_test, pred))

# -------------------------
# STEP 6: ACTUAL VS PREDICTED
# -------------------------
plt.figure()

sorted_index = X_test['YEAR'].argsort()
X_test_sorted = X_test.iloc[sorted_index]
pred_sorted = pred[sorted_index]

plt.scatter(X_test, y_test, color='blue', label='Actual')
plt.plot(X_test_sorted, pred_sorted, color='red', label='Predicted')

plt.title("Actual vs Predicted Rainfall")
plt.legend()

plt.savefig("prediction.png")   # SAVE IMAGE
plt.show()

# -------------------------
# STEP 7: FUTURE PREDICTION
# -------------------------
future_years = pd.DataFrame({'YEAR': [2026, 2027, 2028, 2029, 2030]})
future_pred = model.predict(future_years)

print("\nFUTURE RAINFALL PREDICTION:")
print(future_pred)
