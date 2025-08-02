
import pandas as pd
import random

def generate_record():
    total_tasks = random.randint(10, 40)

    points = sorted([0] + random.sample(range(1, total_tasks), 2) + [total_tasks])
    values = [points[i+1] - points[i] for i in range(3)]
    random.shuffle(values)

    saving, donation, deposit = values

    saving_ratio = saving / total_tasks
    donation_ratio = donation / total_tasks
    deposit_ratio = deposit / total_tasks

    # تقليل التشويش (narrower noise)
    saving_ratio += random.uniform(-0.01, 0.01)
    donation_ratio += random.uniform(-0.01, 0.01)
    deposit_ratio += random.uniform(-0.01, 0.01)

    # تصنيف مقتصر على 3 فئات فقط
    if donation_ratio >= 0.6:
        label = "generous"
    elif saving_ratio >= 0.6:
        label = "saver"
    else:
        label = "spender"

    return {
        "Saving": saving,
        "Donation": donation,
        "Deposit": deposit,
        "TotalTasks": total_tasks,
        "FinalLabel": label
    }

records = [generate_record() for _ in range(300)]
df = pd.DataFrame(records)
df.to_csv("child_behavior.csv", index=False)
print("✅ Dataset with 3 classes (generous, saver, spender) has been created.")
