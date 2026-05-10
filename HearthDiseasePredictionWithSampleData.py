# ==========================================
# HEART DISEASE PREDICTION USING ML
# ==========================================

# Step 1: Import Required Libraries
import pandas as pd
import numpy as np

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# Step 2: Load Dataset
# ==========================================

# Load Cleveland Heart Disease Dataset
heart_disease = fetch_ucirepo(id=45)

# ==========================================
# Step 3: Define Features and Target
# ==========================================

X = heart_disease.data.features
y = heart_disease.data.targets['num']

# ==========================================
# Step 4: Convert Target into Binary
# ==========================================

# 0 = No Disease
# 1 = Disease

y = y.apply(lambda x: 1 if x > 0 else 0)

# Convert dataframe to series
#y = y.squeeze()

# ==========================================
# Step 5: Check Missing Values
# ==========================================

X = X.fillna(X.mean())

# ==========================================
# Step 6: Split Dataset
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==========================================
# Step 7: Feature Scaling
# ==========================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==========================================
# Step 8: Logistic Regression Model
# ==========================================

log_model = LogisticRegression(max_iter=1000)

log_model.fit(X_train, y_train)

# Prediction
log_pred = log_model.predict(X_test)

# Accuracy
log_accuracy = accuracy_score(y_test, log_pred)

print("\nLogistic Regression Accuracy:")
print(log_accuracy)

# ==========================================
# Step 9: Random Forest Model
# ==========================================

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

# Prediction
rf_pred = rf_model.predict(X_test)

# Accuracy
rf_accuracy = accuracy_score(y_test, rf_pred)

print("\nRandom Forest Accuracy:")
print(rf_accuracy)

# ==========================================
# Step 10: 2x2 Confusion Matrix
# ==========================================

cm = confusion_matrix(y_test, rf_pred)

print("\nConfusion Matrix:")
print(cm)

# Heatmap Visualization
plt.figure(figsize=(6,4))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['No Disease', 'Disease'],
    yticklabels=['No Disease', 'Disease']
)

plt.title('2x2 Confusion Matrix - Random Forest')
plt.xlabel('Predicted')
plt.ylabel('Actual')

plt.show()

# ==========================================
# Step 11: Classification Report
# ==========================================

print("\nClassification Report:")
print(classification_report(y_test, rf_pred))

# ==========================================
# Step 12: Feature Importance
# ==========================================

importance = rf_model.feature_importances_
features = X.columns

feature_importance = pd.DataFrame({
    'Feature': features,
    'Importance': importance
})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

print(feature_importance)

# Plot Feature Importance
plt.figure(figsize=(10,6))

sns.barplot(
    x='Importance',
    y='Feature',
    data=feature_importance
)

plt.title('Feature Importance')

plt.show()

# ==========================================
# Step 13: Predict New Patient Data
# ==========================================

# Sample Patient Data
sample_data = np.array([
    [63,1,3,145,233,1,0,150,0,2.3,0,0,1]
])

# Apply Feature Scaling
sample_data = scaler.transform(sample_data)

# Predict using Random Forest
prediction = rf_model.predict(sample_data)

# Display Result
if prediction[0] == 1:
    print("\nPatient has Heart Disease")
else:
    print("\nPatient does NOT have Heart Disease")