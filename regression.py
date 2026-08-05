import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Create a synthetic dataset
np.random.seed(42)
n_samples = 200

data = pd.DataFrame({
    'area_sqft': np.random.randint(600, 3500, n_samples),
    'num_bedrooms': np.random.randint(1, 6, n_samples),
    'location': np.random.choice(['Suburbs', 'Downtown', 'Rural'], n_samples),
    'house_age': np.random.randint(1, 30, n_samples)
})

# Calculate target (price) with standard weights + noise
data['price'] = (
    data['area_sqft'] * 150 +
    data['num_bedrooms'] * 15000 +
    (data['location'] == 'Downtown') * 50000 +
    (data['location'] == 'Suburbs') * 20000 -
    data['house_age'] * 1000 +
    np.random.normal(0, 15000, n_samples)
)

# Introduce missing values for preprocessing test
data.loc[np.random.choice(n_samples, 10), 'area_sqft'] = np.nan

# 2. Features and Target split
X = data.drop(columns=['price'])
y = data['price']

# 3. Preprocessing & Modeling Pipeline
numeric_features = ['area_sqft', 'num_bedrooms', 'house_age']
categorical_features = ['location']

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(drop='first'))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# 4. Train/Test Split & Fit
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model.fit(X_train, y_train)

# 5. Predictions & Evaluation
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R-squared Score (R²): {r2:.4f}")

# 6. Visualization (Actual vs Predicted)
plt.figure(figsize=(8, 5))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.8, color='crimson')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.grid(True)
plt.show()
