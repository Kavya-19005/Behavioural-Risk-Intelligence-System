import numpy as np
import pandas as pd

np.random.seed(42)

n = 4000

data = pd.DataFrame()

# Behavioural Features
data['login_freq_week'] = np.random.normal(5, 2, n).clip(0)
data['avg_assignment_delay_days'] = np.random.normal(2, 2, n).clip(0)
data['attendance_rate'] = np.random.normal(75, 15, n).clip(30, 100)
data['sentiment_score'] = np.random.normal(0, 0.5, n).clip(-1, 1)
data['study_irregularity'] = np.random.normal(3, 1.5, n).clip(0)
data['late_night_activity_ratio'] = np.random.uniform(0, 1, n)
data['forum_participation'] = np.random.poisson(3, n)

# Risk Logic (Behavioural Rule-Based)
risk_score = (
    (6 - data['login_freq_week']) * 2 +
    data['avg_assignment_delay_days'] * 3 +
    (100 - data['attendance_rate']) * 0.5 +
    (-data['sentiment_score']) * 10 +
    data['study_irregularity'] * 2 +
    data['late_night_activity_ratio'] * 5
)

risk_score = (risk_score - risk_score.min()) / (risk_score.max() - risk_score.min())
data['dropout_probability'] = risk_score

# Categorize Burnout Risk
data['burnout_risk'] = pd.cut(
    risk_score,
    bins=[0, 0.33, 0.66, 1.01],  # slightly extend upper bound
    labels=['Low', 'Medium', 'High'],
    include_lowest=True
)

data.to_csv("data/synthetic_dataset.csv", index=False)

print("Dataset generated successfully.")