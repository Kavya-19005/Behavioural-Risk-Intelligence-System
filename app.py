import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="Student Burnout Risk System", layout="wide")

st.title("🎓 Behavioural Risk Intelligence System")
st.markdown("Early Detection of Student Burnout & Dropout Risk")

# -----------------------------
# LOAD DATA
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("data/synthetic_dataset.csv")

data = load_data()
data = data.dropna()

# -----------------------------
# TRAIN / TEST SPLIT
# -----------------------------
X = data.drop(['burnout_risk', 'dropout_probability'], axis=1)
y = data['burnout_risk']

le = LabelEncoder()
y_encoded = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted')
roc = roc_auc_score(y_test, y_prob, multi_class='ovr')
cm = confusion_matrix(y_test, y_pred)

# -----------------------------
# TABS
# -----------------------------
tab1, tab2, tab3 = st.tabs(["📊 Overview", "🔍 Feature Insights", "🎯 Predict Student Risk"])

# ======================================================
# TAB 1 — DATA OVERVIEW
# ======================================================
with tab1:

    st.subheader("Dataset Preview")
    st.dataframe(data.head())

    st.subheader("Burnout Risk Distribution")
    st.bar_chart(data['burnout_risk'].value_counts())

    st.subheader("Dropout Probability Distribution")
    st.line_chart(data['dropout_probability'])

# ======================================================
# TAB 2 — FEATURE IMPORTANCE
# ======================================================
with tab2:
    st.subheader("📈 Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", f"{accuracy:.3f}")
    col2.metric("F1 Score", f"{f1:.3f}")
    col3.metric("ROC-AUC", f"{roc:.3f}")

    st.subheader("Confusion Matrix")

    fig, ax = plt.subplots()
    ax.imshow(cm, cmap="Blues")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, cm[i, j], ha="center", va="center")

    st.pyplot(fig)
    st.subheader("Behavioural Feature Importance")

    importances = pd.Series(model.feature_importances_, index=X.columns)
    importances = importances.sort_values(ascending=True)

    st.bar_chart(importances)

    st.markdown("### Top Behavioural Triggers:")
    top_features = importances.sort_values(ascending=False).head(3)

    for feature in top_features.index:
        st.write(f"• {feature}")

# ======================================================
# TAB 3 — INDIVIDUAL PREDICTION
# ======================================================
with tab3:

    st.subheader("Enter Student Behaviour Data")

    col1, col2 = st.columns(2)

    with col1:
        login_freq = st.number_input("Login Frequency per Week", min_value=0.0, max_value=20.0, value=5.0)
        delay = st.number_input("Average Assignment Delay (days)", min_value=0.0, max_value=15.0, value=2.0)
        attendance = st.number_input("Attendance Rate (%)", min_value=30.0, max_value=100.0, value=75.0)
        sentiment = st.number_input("Sentiment Score (-1 to 1)", min_value=-1.0, max_value=1.0, value=0.0)

    with col2:
        irregularity = st.number_input("Study Irregularity", min_value=0.0, max_value=10.0, value=3.0)
        late_night = st.number_input("Late Night Activity Ratio (0 to 1)", min_value=0.0, max_value=1.0, value=0.3)
        forum = st.number_input("Forum Participation", min_value=0, max_value=20, value=3)

    # Button INSIDE tab3
    if st.button("Predict Risk"):

        input_data = pd.DataFrame([[
            login_freq,
            delay,
            attendance,
            sentiment,
            irregularity,
            late_night,
            forum
        ]], columns=X.columns)

        prediction = model.predict(input_data)
        prediction_label = le.inverse_transform(prediction)[0]
        probability = model.predict_proba(input_data).max()

        st.markdown("## 📌 Prediction Result")
        st.write(f"### Burnout Risk Level: **{prediction_label}**")
        st.write(f"Confidence Score: {round(probability*100, 2)}%")

        # -----------------------------
        # INTERVENTION STRATEGY
        # -----------------------------
        st.markdown("## 🛠 Recommended Intervention")

        if prediction_label == "High":
            st.error("Immediate academic counselling recommended.")
            st.write("• Weekly monitoring")
            st.write("• Peer study group assignment")
            st.write("• Faculty mentoring")
            st.write("• Mental health support session")

        elif prediction_label == "Medium":
            st.warning("Moderate monitoring suggested.")
            st.write("• Study schedule structuring")
            st.write("• Assignment reminders")
            st.write("• Encourage class participation")

        else:
            st.success("Student is currently stable.")
            st.write("• Continue regular monitoring")
            st.write("• Encourage engagement activities")

        # -----------------------------
        # SHAP EXPLANATION (STABLE VERSION)
        # -----------------------------
        st.markdown("## 🔍 Behavioural Explanation (Why this risk?)")

        explainer = shap.Explainer(model, X)
        shap_values = explainer(input_data)

        # Extract SHAP values properly
        shap_for_instance = shap_values.values[0]

        # If multi-class, pick predicted class
        if len(shap_for_instance.shape) > 1:
            shap_for_instance = shap_for_instance[:, prediction[0]]

        shap_df = pd.DataFrame({
            "Feature": X.columns,
            "Impact": shap_for_instance
        })

        shap_df["Absolute Impact"] = shap_df["Impact"].abs()
        shap_df = shap_df.sort_values(by="Absolute Impact", ascending=False)

        st.dataframe(shap_df[["Feature", "Impact"]])

        st.markdown("### Top Behavioural Drivers:")
        for feature in shap_df.head(3)["Feature"]:
            st.write(f"• {feature}")
# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.markdown("Behavioural Analytics Hackathon | Student Burnout Prediction System")