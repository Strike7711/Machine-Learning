import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import seaborn as sns
# import warnings


# warnings.filterwarnings('ignore')
df = pd.read_csv(r"C:\Users\Ткачев Михаил\OneDrive\Рабочий стол\УЧЕБА\Training\Car_Price_Prediction.csv")
print(df.head())
print(df.info(), '\n')

df.describe().plot(kind='line', color=['g', 'r', 'b', 'y'])
plt.show()
print(df.isnull().sum(), '\n')
print("Дубликаты", df.duplicated().sum())
print(df.dtypes, '\n')

print(df['Price'].round().astype(int))  # округлили вниз признак "цена"

X = df[['Year', 'Engine Size', 'Mileage']]
y = df['Price']

x_train, x_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.3)
model = LinearRegression()
model.fit(x_test, y_test)
y_pred = model.predict(x_test)

plt.style.use('dark_background')
sns.scatterplot(x=y_test, y=y_pred, marker='*', color='teal')
plt.title('The predicted and actual data info')
plt.grid(True)
# plt.legend()
plt.tight_layout()
plt.show()

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
score = r2_score(y_test, y_pred)

print('\n', 'the mean absolute error:', mae)
print('The mean squared error:', mse)
print('the score is :', score)
