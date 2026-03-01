#  Behavioural Risk Intelligence System  
### Early Detection of Student Burnout & Dropout Risk

##  Overview

This project presents a Behavioural Analytics system designed to detect early signs of student burnout and dropout risk using behavioural indicators such as LMS engagement, attendance trends, submission delays, and sentiment signals.

Unlike traditional academic monitoring systems that react after performance declines, this system proactively identifies behavioural drift and engagement decay before academic damage occurs.

---

##  Problem Statement

Universities often identify student burnout only after grades decline. Early behavioural signals such as reduced LMS activity, increased submission delays, and declining attendance can indicate burnout risk much earlier.

This project builds a predictive behavioural intelligence engine that:

- Predicts Burnout Risk Level (Low / Medium / High)
- Estimates Dropout Probability
- Identifies Key Behavioural Triggers
- Recommends Personalized Intervention Strategies

---

##  Dataset

Since real behavioural datasets are not publicly available, a synthetic dataset was generated.

### Dataset Details:
- Type: Synthetic
- Number of Records: 4000
- Features:
  - login_freq_week
  - avg_assignment_delay_days
  - attendance_rate
  - sentiment_score
  - study_irregularity
  - late_night_activity_ratio
  - forum_participation

### Data Generation Logic

Behavioural risk score was generated using weighted behavioural rules:
- Low engagement increases risk
- High delay increases risk
- Low attendance increases risk
- Negative sentiment increases risk
- Irregular study patterns increase risk

The final burnout risk category was derived from normalized behavioural risk score.

---

##  Model Architecture

### Train-Test Split
- 80% Training
- 20% Testing

### Model Used
- Random Forest Classifier

### Why Random Forest?
- Handles non-linear behavioural patterns
- Robust to noisy behavioural data
- Provides feature importance for interpretability

---

##  Model Performance

- Accuracy
- Weighted F1 Score
- ROC-AUC (One-vs-Rest)
- Confusion Matrix

The model demonstrates strong classification performance across all risk levels.

---

##  Explainability

To ensure transparency, SHAP (SHapley Additive exPlanations) was used to:

- Explain individual student predictions
- Identify top behavioural drivers
- Provide interpretable decision support

This ensures the system is not a black-box predictor but an explainable behavioural AI system.

---

##  Intervention Strategy

Based on predicted risk:

### High Risk
- Immediate counselling
- Weekly monitoring
- Peer study group
- Faculty mentoring

### Medium Risk
- Structured scheduling
- Assignment reminders
- Engagement encouragement

### Low Risk
- Regular monitoring
- Maintain positive engagement

---

##  Dashboard

Built using Streamlit.

Features:
- Dataset Overview
- Risk Distribution
- Model Performance Metrics
- Feature Importance
- Individual Student Risk Prediction
- Behavioural Explanation using SHAP

Run locally:

```bash
streamlit run app.py