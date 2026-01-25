import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

# 1. Load Dataset
wine = load_wine()
df = pd.DataFrame(wine.data, columns=wine.feature_names)
df['cultivar'] = wine.target

# 2. Feature Selection (Selecting 6 features as required)
selected_features = [
    'alcohol', 'malic_acid', 'ash', 
    'alcalinity_of_ash', 'magnesium', 'flavanoids'
]
X = df[selected_features]
y = df['cultivar']

# 3. Data Preprocessing
# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature Scaling (Mandatory)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Model Training (Random Forest)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# 5. Evaluation
predictions = model.predict(X_test_scaled)
print(f"Accuracy: {accuracy_score(y_test, predictions)}")
print(classification_report(y_test, predictions))

# 6. Save Model and Scaler
os.makedirs('model', exist_ok=True)
joblib.dump(model, 'model/wine_cultivar_model.pkl')
joblib.dump(scaler, 'model/scaler.pkl') # Essential for the web app to scale input
print("Model and Scaler saved successfully!")