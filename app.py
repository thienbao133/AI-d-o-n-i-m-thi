import streamlit as st
import pickle
import numpy as np
import shap
import matplotlib.pyplot as plt


# Hàm dự đoán điểm
def predict_score(model, hours, classwork, homework):
    user_input = np.array([[hours, classwork, homework]])
    prediction = model.predict(user_input)[0]
    predicted_score = np.clip(prediction, 0, 10)
    return predicted_score, user_input


# Hàm lấy SHAP values
def get_shap_info(model, user_input):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(user_input)
    
    # Nếu multi-output, lấy output đầu tiên
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_values = shap_values[0]  # lấy 1D array cho 1 mẫu
    
    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = base_value[0]
    
    return shap_values, base_value


# Hàm hiển thị SHAP
def display_shap(shap_values, base_value, user_input, feature_names):
    st.subheader("Giải thích vì sao mô hình dự đoán như vậy:")
    
    for i, feature in enumerate(feature_names):
        value = user_input[0][i]
        contribution = shap_values[i]
        effect = "🔺 tăng" if contribution > 0 else "🔻 giảm"
        st.write(f"- **{feature} ({value})**: góp phần {effect} **{abs(contribution):.2f} điểm**")
    
    st.write(
        f"Tổng hợp lại, điểm cơ sở là **{base_value:.2f}**, "
        f"sau khi cộng/trừ các yếu tố trên, mô hình dự đoán ra **{np.clip(np.sum(shap_values)+base_value,0,10):.2f}** điểm."
    )
    
    # Biểu đồ SHAP
    st.subheader("Biểu đồ tác động của từng yếu tố")
    colors = ['red' if val > 0 else 'blue' for val in shap_values]
    fig, ax = plt.subplots()
    ax.barh(feature_names, shap_values, color=colors)
    ax.set_xlabel("Mức độ ảnh hưởng đến điểm dự đoán")
    ax.set_title("Biểu đồ tác động của từng yếu tố")
    st.pyplot(fig)


# Main App
# Load mô hình
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("🎓 Ứng dụng AI Dự đoán Điểm Thi Sinh Viên")
st.write(
    "Dự đoán điểm thi dựa trên **số giờ học**, "
    "**điểm bài tập trên lớp**, và **điểm bài tập về nhà**."
)

# Input người dùng
hours = st.number_input("Số giờ học", min_value=0.0, max_value=20.0, step=0.5)
classwork = st.number_input("Điểm bài tập trên lớp (0-10)", min_value=0.0, max_value=10.0, step=0.5)
homework = st.number_input("Điểm bài tập về nhà (0-10)", min_value=0.0, max_value=10.0, step=0.5)

feature_names = ['Số giờ học', 'Bài tập trên lớp', 'Bài tập về nhà']

if st.button("Dự đoán điểm thi"):
    predicted_score, user_input = predict_score(model, hours, classwork, homework)
    st.success(f"Điểm thi dự đoán: **{predicted_score:.2f}**")
    
    shap_values, base_value = get_shap_info(model, user_input)
    display_shap(shap_values, base_value, user_input, feature_names)
