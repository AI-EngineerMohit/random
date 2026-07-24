import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# -----------------------------
# Sample Dataset
# -----------------------------
data = {
    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Marks": [15, 25, 35, 45, 55, 65, 75, 85, 92, 98]
}

df = pd.DataFrame(data)

# -----------------------------
# Train Model
# -----------------------------
X = df[["Study_Hours"]]
y = df["Marks"]

model = LinearRegression()
model.fit(X, y)

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Marks Prediction", page_icon="📚")

st.title("📚 Student Marks Prediction")
st.write("Predict marks based on study hours using Machine Learning.")

# Display dataset
if st.checkbox("Show Training Data"):
    st.dataframe(df)

# User Input
hours = st.slider("Select Study Hours", 0.0, 12.0, 5.0, 0.5)

# Prediction
prediction = model.predict([[hours]])[0]

# Display Result
st.subheader("Predicted Marks")
st.success(f"If a student studies **{hours} hours**, the predicted marks are **{prediction:.2f}**.")

# Graph
st.subheader("Training Data")

chart_df = df.copy()
st.line_chart(chart_df.set_index("Study_Hours"))

# Model Information
st.subheader("Model Details")
st.write(f"**Intercept:** {model.intercept_:.2f}")
st.write(f"**Coefficient:** {model.coef_[0]:.2f}")