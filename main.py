import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
data = pd.read_excel("youtube_data.xlsx")

#1
# print(data.head())

#2
# iki = data[["Likes","Comments","Views"]].corr()
# print(data.describe())
# print(iki)

#3

# X = data[["Likes", "Comments"]]
# y = data["Views"]

# model = LinearRegression()
# model.fit(X, y)

# print("Coef:", model.coef_)
# print("Intercept:", model.intercept_)


#4

X = data["Likes"].values
Y = data["Views"].values


m = 0
b = 0

learning_rate = 0.0001
epochs = 1000
n = len(X)

errors = []

for epoch in range(epochs):

    Y_pred = m * X + b

    error = ((Y - Y_pred) ** 2).mean()
    errors.append(error)

    dm = (-2 / n) * ((Y - Y_pred) * X).sum()
    db = (-2 / n) * (Y - Y_pred).sum()

    m = m - learning_rate * dm
    b = b - learning_rate * db

    if epoch % 100 == 0:
        print(f"Iteration {epoch}: Error = {error:.4f}")

print(f"m = {m:.4f}")
print(f"b = {b:.4f}")


#5 

plt.figure(figsize=(8,5))
plt.plot(errors)
plt.title("Gradient Descent Error")
plt.xlabel("Iteration")
plt.ylabel("Error")
plt.grid(True)
plt.show()


#6
likes = int(input("Likes:"))
comments = int(input("Comment: "))

predicted_views = m * likes + b
print()
print(f"Like: {likes}")
print(f"Comments: {comments}")
print(f"Pre Views: {predicted_views:.0f}")


#7
#derse sorusacm

