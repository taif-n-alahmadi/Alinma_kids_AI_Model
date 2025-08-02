
import pandas as pd
import joblib

# تحميل النموذج المدرب
model = joblib.load('child_behavior_model.pkl')

# بيانات اختبار لطفل
test_data = pd.DataFrame([{
    "Saving": 2,
    "Donation": 2,
    "Deposit": 8,
    "TotalTasks": 12
}])

# حساب الميزات المشتقة
test_data["SavingRatio"] = test_data["Saving"] / test_data["TotalTasks"]
test_data["DonationRatio"] = test_data["Donation"] / test_data["TotalTasks"]
test_data["DepositRatio"] = test_data["Deposit"] / test_data["TotalTasks"]

# الترتيب كما في التدريب
features = ["Saving", "Donation", "Deposit", "TotalTasks",
            "SavingRatio", "DonationRatio", "DepositRatio"]

# التنبؤ
prediction = model.predict(test_data[features])
label = prediction[0]

# تفسير مبسّط لكل تصنيف
explanations = {
    "saver": "الطفل يفضل الادخار — ممتاز!",
    "spender": "الطفل يصرف كثير أو يودع — يحتاج توازن.",
    "generous": "الطفل كريم بالتبرع 👏"
}

print("Predicted Final Behavior Label:", label)
print("Explanation:", explanations.get(label, "لا يوجد تفسير"))
