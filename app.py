import pickle
import pandas as pd
import streamlit as st

# Настройка страницы
st.set_page_config(page_title="Прогноз риска диабета", page_icon="🩺", layout="centered")

# Загрузка обученной модели и scaler (кэшируется для быстрой работы)
@st.cache_resource
def load_artifacts():
    with open("diabetes_model.pkl", "rb") as f:
        return pickle.load(f)

artifacts = load_artifacts()
model = artifacts["model"]
scaler = artifacts["scaler"]
features = artifacts["features"]

st.title("🩺 Прогнозирование риска сахарного диабета")
st.write("Введите показатели пациента и нажмите **«Рассчитать риск»**.")

# Форма ввода медико-биологических и социально-поведенческих показателей
with st.form("diabetes_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Возраст (Age), лет", min_value=18, max_value=100, value=45)
        bmi = st.number_input("Индекс массы тела (BMI)", min_value=10.0, max_value=60.0, value=26.5, step=0.1)
        waist = st.number_input("Окружность талии (Waist_circumference), см", min_value=40, max_value=200, value=84)
        sex = st.selectbox("Пол (Sex, код из датасета)", options=[0, 1])
        edu = st.selectbox("Уровень образования (Education_level)", options=[1, 2, 3, 4, 5, 6], index=4)
        marital = st.selectbox("Семейное положение (Marital_status)", options=[1, 2, 3, 4, 5], index=1)

    with col2:
        labor = st.selectbox("Трудовой статус (Labor_status)", options=[1, 2, 3, 4, 6, 7, 8, 9, 10], index=1)
        smoking = st.selectbox("Курение (Smoking)", options=[0, 1], format_func=lambda x: "Да (1)" if x == 1 else "Нет (0)")
        alcohol = st.selectbox("Алкоголь (Alcohol_drinking)", options=[0, 1], format_func=lambda x: "Да (1)" if x == 1 else "Нет (0)")
        inactivity = st.selectbox("Низкая физическая активность (Physical_inactivity)", options=[0, 1], format_func=lambda x: "Да (1)" if x == 1 else "Нет (0)")
        salt = st.selectbox("Высокое потребление соли (High_salt_intake)", options=[0, 1], format_func=lambda x: "Да (1)" if x == 1 else "Нет (0)")

    submitted = st.form_submit_button("Рассчитать риск")

# Получение прогноза при нажатии кнопки
if submitted:
    input_data = pd.DataFrame([{
        "Age": age,
        "Sex": sex,
        "Education_level": edu,
        "Marital_status": marital,
        "Labor_status": labor,
        "Smoking": smoking,
        "Alcohol_drinking": alcohol,
        "Physical_inactivity": inactivity,
        "High_salt_intake": salt,
        "BMI": bmi,
        "Waist_circumference": waist
    }])[features]

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0, 1]

    st.subheader("Результат прогноза")
    st.metric(label="Вероятность диабета", value=f"{probability * 100:.1f}%")

    if prediction == 1:
        st.error("Высокий риск диабета (класс 1). Рекомендуется консультация врача и дообследование.")
    else:
        st.success("Низкий риск диабета (класс 0).")
