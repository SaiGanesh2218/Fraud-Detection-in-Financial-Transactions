import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, roc_auc_score, roc_curve
)
from imblearn.over_sampling import SMOTE
import joblib
import warnings
warnings.filterwarnings("ignore")
# ==============================================================
# STEP 1: Generate Synthetic Dataset (10 000 records)
# ==============================================================
np.random.seed(42)
n = 10000
data = {
    "transaction_id": np.arange(1, n + 1),
    "transaction_amount": np.random.randint(20, 50000, n),
    "transaction_type": np.random.choice(["Online", "Offline", "POS", "Transfer"], n),
    "merchant_type": np.random.choice(
        ["Electronics", "Food", "Travel", "Fashion", "Grocery", "Entertainment"], n),
    "customer_age": np.random.randint(18, 80, n),
    "account_balance": np.random.randint(500, 200000, n),
    "time_of_day": np.random.choice(["Morning", "Afternoon", "Evening", "Night"], n),
    "is_international": np.random.choice([0, 1], n, p=[0.93, 0.07]),
    "device_trust_score": np.random.uniform(0.1, 1.0, n),
    "customer_region": np.random.choice(["Urban", "Rural", "Suburban"], n, p=[0.6, 0.2, 0.2]),
    "merchant_risk_score": np.random.uniform(0.1, 1.0, n),
    "past_fraud_count": np.random.poisson(0.3, n),
    "avg_monthly_spent": np.random.randint(1000, 80000, n)
}
fraud_prob = (
    0.1 * (data["transaction_amount"] > 30000)
    + 0.25 * (np.array(data["is_international"]) == 1)
    + 0.3 * (np.array(data["device_trust_score"]) < 0.4)
    + 0.2 * (np.array(data["merchant_risk_score"]) > 0.8)
    + 0.15 * (np.array(data["past_fraud_count"]) > 2)
).clip(0, 1)
data["is_fraud"] = np.random.binomial(1, fraud_prob)
df = pd.DataFrame(data)
print(f"✅ Dataset Generated — Shape: {df.shape}")
print(df["is_fraud"].value_counts(normalize=True))
df.to_excel("fraud_dataset.xlsx", index=False)
print("💾 Saved dataset as 'fraud_dataset.xlsx'")
# ==============================================================
# STEP 2: Pre-Processing
# ==============================================================
label_encoders = {}
for col in ["transaction_type", "merchant_type", "time_of_day", "customer_region"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le
X = df.drop(["transaction_id", "is_fraud"], axis=1)
y = df["is_fraud"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.25, random_state=42, stratify=y)
# ==============================================================
# STEP 3: Handle Class Imbalance with SMOTE
# ==============================================================
print("\n🔄 Applying SMOTE to balance classes ...")
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
print("Before:", np.bincount(y_train))
print("After :", np.bincount(y_train_res))
# ==============================================================
# STEP 4: Train Models
# ==============================================================
models = {
    "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42),
    "SVM": SVC(kernel='rbf', probability=True, random_state=42),
    "Logistic Regression": LogisticRegression(random_state=42)
}
results = {}
for name, model in models.items():
    print(f"\n🔹 Training {name}...")
    model.fit(X_train_res, y_train_res)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(confusion_matrix(y_test, preds))
    print(classification_report(y_test, preds))
    results[name] = {"model": model, "accuracy": acc, "auc": auc}
# ==============================================================
# STEP 5: Compare Models
# ==============================================================
acc_df = pd.DataFrame({
    "Model": list(results.keys()),
    "Accuracy": [results[m]["accuracy"] for m in results],
    "AUC Score": [results[m]["auc"] for m in results]
})
print("\n📊 Model Comparison:\n", acc_df)
plt.bar(acc_df["Model"], acc_df["Accuracy"])
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.show()
# ==============================================================
# STEP 6: Feature Importance (RandomForest)
# ==============================================================
rf_model = results["Random Forest"]["model"]
importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values()
importances.tail(10).plot(kind="barh")
plt.title("Top 10 Important Features (RandomForest)")
plt.show()
# ==============================================================
# STEP 7: ROC Curves & Alerts
# ==============================================================
plt.figure(figsize=(8, 6))
max_auc = 0
for name, model in models.items():
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    max_auc = max(max_auc, auc)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.2f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.show()
if max_auc > 0.95:
    print("⚠️  Suspiciously high AUC — model may be overfitting or data too separable.")
elif max_auc < 0.70:
    print("⚠️  Model performance weak — review features or resampling.")
else:
    print("✅ Model performance within realistic range.")
# ==============================================================
# STEP 8: Save Trained Model and Scaler
# ==============================================================
joblib.dump(rf_model, "fraud_rf_model.pkl")
joblib.dump(scaler, "fraud_scaler.pkl")
print("💾 Models saved: 'fraud_rf_model.pkl', 'fraud_scaler.pkl'")
# ==============================================================
# STEP 9: Interactive Prediction
# ==============================================================
def predict_new_transaction():
    print("\n--- 🔮 Predict New Transaction ---")
    amount = float(input("Transaction Amount: "))
    t_type = input("Transaction Type (Online/Offline/POS/Transfer): ")
    m_type = input("Merchant Type (Electronics/Food/Travel/Fashion/Grocery/Entertainment): ")
    age = int(input("Customer Age: "))
    balance = float(input("Account Balance: "))
    tod = input("Time of Day (Morning/Afternoon/Evening/Night): ")
    intl = int(input("Is International? (1/0): "))
    trust = float(input("Device Trust Score (0.0-1.0): "))
    region = input("Region (Urban/Rural/Suburban): ")
    risk = float(input("Merchant Risk Score (0.1-1.0): "))
    past = int(input("Past Fraud Count: "))
    spent = float(input("Avg Monthly Spent: "))
    input_data = pd.DataFrame([{
        "transaction_amount": amount,
        "transaction_type": label_encoders["transaction_type"].transform([t_type])[0],
        "merchant_type": label_encoders["merchant_type"].transform([m_type])[0],
        "customer_age": age,
        "account_balance": balance,
        "time_of_day": label_encoders["time_of_day"].transform([tod])[0],
        "is_international": intl,
        "device_trust_score": trust,
        "customer_region": label_encoders["customer_region"].transform([region])[0],
        "merchant_risk_score": risk,
        "past_fraud_count": past,
        "avg_monthly_spent": spent
    }])
    scaled = scaler.transform(input_data)
    pred_prob = rf_model.predict_proba(scaled)[0, 1]
    pred = int(pred_prob > 0.5)
    print(f"\n🧾 Fraud Probability: {pred_prob:.2f}")
    print("🚨 FRAUDULENT TRANSACTION" if pred == 1 else "✅ LEGIT TRANSACTION")