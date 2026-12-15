import pickle
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("Housing.csv")
df = df.drop_duplicates().dropna()

print(df.shape)
print(df.describe())

features = ["area", "bedrooms", "bathrooms", "stories", "parking", "mainroad", "airconditioning"]
X = df[features].copy()
y = df["price"]

X["mainroad"] = (X["mainroad"] == "yes").astype(int)
X["airconditioning"] = (X["airconditioning"] == "yes").astype(int)

print("\nCorrelation with price:")
print(X.assign(price=y).corr()["price"].drop("price").sort_values(ascending=False))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("\nR2 score:", round(r2_score(y_test, pred), 4))
print("MAE:", round(mean_absolute_error(y_test, pred), 2))
print("RMSE:", round(mean_squared_error(y_test, pred) ** 0.5, 2))

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\nModel saved as model.pkl")
