from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# تحميل النموذج
model = joblib.load('child_behavior_model.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    try:
        # استخراج القيم
        saving = data['Saving']
        donation = data['Donation']
        deposit = data['Deposit']
        total_tasks = data['TotalTasks']

        # تجهيز البيانات
        test_data = pd.DataFrame([{
            "Saving": saving,
            "Donation": donation,
            "Deposit": deposit,
            "TotalTasks": total_tasks
        }])

        # حساب الميزات المشتقة
        test_data["SavingRatio"] = saving / total_tasks
        test_data["DonationRatio"] = donation / total_tasks
        test_data["DepositRatio"] = deposit / total_tasks

        # الميزات المطلوبة
        features = ["Saving", "Donation", "Deposit", "TotalTasks",
                    "SavingRatio", "DonationRatio", "DepositRatio"]

        # التنبؤ
        prediction = model.predict(test_data[features])
        label = prediction[0]

        return jsonify({
            'label': label
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
