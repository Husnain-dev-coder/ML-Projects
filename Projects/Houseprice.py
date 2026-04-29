import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings


# ── Create realistic house dataset ────────────────────────────
np.random.seed(42)  # so we get same random numbers every run
n = 200 

# Features
size_marla    = np.random.randint(5, 50, n)           # 5 to 50 marla
num_rooms     = np.random.randint(2, 8, n)            # 2 to 7 rooms
house_age     = np.random.randint(1, 30, n)           # 1 to 30 years old
distance_city = np.random.randint(1, 20, n)           # km from city center

# Price formula (we define the real pattern + some noise)
# Price in lac rupees
price = (
    size_marla    * 8.5   +   # each marla adds 8.5 lac
    num_rooms     * 5.0   +   # each room adds 5 lac
    house_age     * (-1.2)+   # older = cheaper
    distance_city * (-2.0)+   # farther = cheaper
    np.random.normal(0, 10, n)# random noise (real world is never perfect)
)

# Put into DataFrame
df = pd.DataFrame({
    'size_marla':    size_marla,
    'num_rooms':     num_rooms,
    'house_age':     house_age,
    'distance_city': distance_city,
    'price_lac':     price.round(2)
})

print(f"Dataset shape: {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nBasic stats:\n{df.describe().round(2)}")

# fig, axes = plt.subplots(2, 2, figsize=(12, 9))
# fig.suptitle('House Price Dataset — EDA', fontsize=15)
# ── EDA ───────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle('House Price Dataset — EDA', fontsize=15)

# Plot 1: Price distribution
axes[0,0].hist(df['price_lac'], bins=20, color='steelblue', edgecolor='black')
axes[0,0].set_title('Price Distribution')
axes[0,0].set_xlabel('Price (Lac)')
axes[0,0].set_ylabel('Count')

# Plot 2: Size vs Price
axes[0,1].scatter(df['size_marla'], df['price_lac'],
                  alpha=0.6, color='coral')
axes[0,1].set_title('Size vs Price')
axes[0,1].set_xlabel('Size (Marla)')
axes[0,1].set_ylabel('Price (Lac)')

# Plot 3: Correlation heatmap
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm',
            ax=axes[1,0], fmt='.2f')
axes[1,0].set_title('Correlation Heatmap')

# Plot 4: Price by number of rooms
df.groupby('num_rooms')['price_lac'].mean().plot(
    kind='bar', ax=axes[1,1], color='mediumpurple', edgecolor='black')
axes[1,1].set_title('Avg Price by Number of Rooms')
axes[1,1].set_xlabel('Rooms')
axes[1,1].set_ylabel('Avg Price (Lac)')

plt.tight_layout()
plt.savefig('eda_houses.png', dpi=150, bbox_inches='tight')
plt.show()
print("EDA plots saved!")

# ── Prepare Features & Target ─────────────────────────────────
X = df.drop('price_lac', axis=1)   # everything except price = features
y = df['price_lac']                 # price = target

print(f"Features shape: {X.shape}")   # (200, 4)
print(f"Target shape:   {y.shape}")   # (200,)
print(f"\nFeature columns: {list(X.columns)}")

# ── Train / Test Split ────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20% for testing
    random_state=42     # reproducible split
)

print(f"\nTraining samples: {X_train.shape[0]}")  # 160
print(f"Testing samples:  {X_test.shape[0]}")    # 40

# ── Feature Scaling ───────────────────────────────────────────
# Why? size is in marlas (5-50), distance in km (1-20)
# Different scales confuse the model — we normalize everything
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # learn scale FROM train only
X_test_scaled  = scaler.transform(X_test)        # apply same scale to test

print("\nScaling done! All features now on same scale.")
# ── Train Linear Regression ───────────────────────────────────
model = LinearRegression()
model.fit(X_train_scaled, y_train)   # THIS is where learning happens

print("Model trained!")
print("\n── What the model learned ──")
feature_names = X.columns
for name, coef in zip(feature_names, model.coef_):
    print(f"  {name:20s}: {coef:+.4f}")
print(f"  {'bias (intercept)':20s}: {model.intercept_:.4f}")

# ── Make Predictions ──────────────────────────────────────────
y_pred = model.predict(X_test_scaled)

# ── Calculate Metrics ─────────────────────────────────────────
mae  = mean_absolute_error(y_test, y_pred)
mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2   = r2_score(y_test, y_pred)

print("=" * 40)
print("MODEL EVALUATION RESULTS")
print("=" * 40)
print(f"MAE  (avg error):      {mae:.2f} lac")
print(f"RMSE (std of errors):  {rmse:.2f} lac")
print(f"R²   (accuracy):       {r2:.4f}")
print(f"\nModel explains {r2*100:.1f}% of price variation")

# ── Plot: Actual vs Predicted ──────────────────────────────────
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.7, color='steelblue', edgecolor='black')
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         'r--', lw=2, label='Perfect prediction')
plt.xlabel('Actual Price (Lac)')
plt.ylabel('Predicted Price (Lac)')
plt.title('Actual vs Predicted House Prices')
plt.legend()
plt.tight_layout()
plt.savefig('predictions.png', dpi=150)
plt.show()

# ── Predict YOUR house ────────────────────────────────────────
print("\n" + "=" * 40)
print("PREDICT A NEW HOUSE")
print("=" * 40)

# Enter any house details here
new_house = pd.DataFrame({
    'size_marla':    [10],   # 10 marla
    'num_rooms':     [4],    # 4 rooms
    'house_age':     [5],    # 5 years old
    'distance_city': [3]     # 3 km from city
})

# Scale it the same way as training data
new_house_scaled = scaler.transform(new_house)

# Predict
predicted_price = model.predict(new_house_scaled)[0]
print(f"House Details:  10 marla | 4 rooms | 5 years old | 3km from city")
print(f"Predicted Price: {predicted_price:.2f} Lac")

# Try different sizes
print("\n── Price by size (same area, 4 rooms, 5yr, 3km) ──")
for size in [5, 10, 15, 20, 30]:
    house = pd.DataFrame({
        'size_marla': [size], 'num_rooms': [4],
        'house_age': [5], 'distance_city': [3]
    })
    price_pred = model.predict(scaler.transform(house))[0]
    print(f"  {size:2d} marla → {price_pred:.1f} Lac")