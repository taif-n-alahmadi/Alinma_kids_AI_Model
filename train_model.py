import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# تحميل البيانات المعدلة بدون Investment
df = pd.read_csv("child_behavior.csv")

# الميزات المشتقة
df["SavingRatio"] = df["Saving"] / df["TotalTasks"]
df["DonationRatio"] = df["Donation"] / df["TotalTasks"]
df["DepositRatio"] = df["Deposit"] / df["TotalTasks"]

# الميزات والهدف
features = ["Saving", "Donation", "Deposit", "TotalTasks",
            "SavingRatio", "DonationRatio", "DepositRatio"]
X = df[features]
y = df["FinalLabel"]

# تقسيم البيانات
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# تدريب النموذج
model = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# التنبؤ والتقييم
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy of the model: {:.2f}%".format(accuracy * 100))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# حفظ النموذج
joblib.dump(model, 'child_behavior_model.pkl')
print("\nModel saved as 'child_behavior_model.pkl'")
