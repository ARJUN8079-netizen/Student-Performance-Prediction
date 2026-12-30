import streamlit as st
import pandas as pd
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

# Load trained model
@st.cache_resource
def load_model():
    model_path = os.path.join(
        os.path.dirname(__file__),
        "student_model.pkl"
    )
    return joblib.load(model_path)

try:
    model = load_model()
except Exception as e:
    st.error(f"Model Loading Error: {e}")
    st.stop()

# App heading
st.title("🎓 Student Performance Prediction System")
st.write("Enter student details to predict Final Percentage.")

st.divider()

# Student details
st.subheader("Student Information")

student_id = st.number_input("Student ID", min_value=1, value=1, step=1)
age = st.number_input("Age", min_value=0, value=18)
gender = st.selectbox("Gender", ["Male", "Female"])
student_class = st.number_input("Class", min_value=0, value=10)

study_hours = st.number_input(
    "Study Hours Per Day", min_value=0.0, value=3.0
)

attendance = st.number_input(
    "Attendance Percentage",
    min_value=0.0, max_value=100.0, value=80.0
)

parental_education = st.selectbox(
    "Parental Education",
    ["High School", "Graduate", "Postgraduate"]
)

internet_access = st.selectbox("Internet Access", ["Yes", "No"])

extracurricular = st.selectbox(
    "Extracurricular Activities", ["Yes", "No"]
)

math_score = st.number_input(
    "Math Score", min_value=0.0, max_value=100.0, value=70.0
)

science_score = st.number_input(
    "Science Score", min_value=0.0, max_value=100.0, value=70.0
)

english_score = st.number_input(
    "English Score", min_value=0.0, max_value=100.0, value=70.0
)

previous_score = st.number_input(
    "Previous Year Score",
    min_value=0.0, max_value=100.0, value=70.0
)

performance_level = st.selectbox(
    "Performance Level",
    ["Good", "Excellent", "Average", "Poor"]
)

pass_fail = st.selectbox("Pass/Fail", ["Pass", "Fail"])

st.divider()

# Prediction button
if st.button("Predict Final Percentage", use_container_width=True):

    input_data = pd.DataFrame([{
        "Student_ID": student_id,
        "Age": age,
        "Gender": gender,
        "Class": student_class,
        "Study_Hours_Per_Day": study_hours,
        "Attendance_Percentage": attendance,
        "Parental_Education": parental_education,
        "Internet_Access": internet_access,
        "Extracurricular_Activities": extracurricular,
        "Math_Score": math_score,
        "Science_Score": science_score,
        "English_Score": english_score,
        "Previous_Year_Score": previous_score,
        "Performance_Level": performance_level,
        "Pass_Fail": pass_fail
    }])

    try:
        # Remove Student_ID because it was removed during training
        input_data = input_data.drop(
            columns=["Student_ID"]
        )

        prediction = model.predict(input_data)[0]

        st.success(
            f"Predicted Final Percentage: {prediction:.2f}%"
        )

    except Exception as e:
        st.error(f"Prediction Error: {e}")