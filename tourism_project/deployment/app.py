import streamlit as st
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download

HF_USER = "ninadgl45"                      # <-- replace with your Hugging Face username
MODEL_REPO = f"{HF_USER}/tourism-wellness-model"
MODEL_FILE = "best_tourism_model_v1.joblib"
THRESHOLD = 0.45

@st.cache_resource
def load_model():
    path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
    return joblib.load(path)

model = load_model()

st.set_page_config(page_title="Wellness Tourism Package Predictor", page_icon="🧳")
st.title("🧳 Wellness Tourism Package Prediction")
st.write("Enter the customer details below to predict whether the customer is likely to purchase the "
         "**Wellness Tourism Package**.")

# ---------------- Customer details ----------------
col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=35)
    typeof_contact = st.selectbox("Type of Contact", ["Company Invited", "Self Enquiry"])
    city_tier = st.selectbox("City Tier", [1, 2, 3])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    num_person = st.number_input("Number of Persons Visiting", min_value=1, max_value=10, value=3)
    pref_star = st.selectbox("Preferred Property Star", [3.0, 4.0, 5.0])
    marital = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Unmarried"])
    num_trips = st.number_input("Number of Trips (per year)", min_value=0, max_value=25, value=3)
with col2:
    passport = st.selectbox("Has Passport?", ["Yes", "No"])
    own_car = st.selectbox("Owns a Car?", ["Yes", "No"])
    num_children = st.number_input("Number of Children Visiting (below 5)", min_value=0, max_value=5, value=0)
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    monthly_income = st.number_input("Monthly Income", min_value=1000, max_value=200000, value=20000, step=500)

# ---------------- Interaction details ----------------
st.subheader("Customer Interaction Details")
col3, col4 = st.columns(2)
with col3:
    pitch_score = st.slider("Pitch Satisfaction Score", 1, 5, 3)
    product_pitched = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
with col4:
    num_followups = st.number_input("Number of Follow-ups", min_value=0, max_value=10, value=3)
    pitch_duration = st.number_input("Duration of Pitch (minutes)", min_value=1, max_value=130, value=15)

input_df = pd.DataFrame([{
    "Age": age,
    "TypeofContact": typeof_contact,
    "CityTier": city_tier,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": num_person,
    "PreferredPropertyStar": pref_star,
    "MaritalStatus": marital,
    "NumberOfTrips": num_trips,
    "Passport": 1 if passport == "Yes" else 0,
    "OwnCar": 1 if own_car == "Yes" else 0,
    "NumberOfChildrenVisiting": num_children,
    "Designation": designation,
    "MonthlyIncome": monthly_income,
    "PitchSatisfactionScore": pitch_score,
    "ProductPitched": product_pitched,
    "NumberOfFollowups": num_followups,
    "DurationOfPitch": pitch_duration,
}])

if st.button("Predict"):
    proba = model.predict_proba(input_df)[:, 1][0]
    pred = int(proba >= THRESHOLD)
    st.write(f"**Purchase probability:** {proba:.2%}")
    if pred == 1:
        st.success("✅ Likely to purchase the Wellness Tourism Package - prioritise this customer.")
    else:
        st.warning("❌ Unlikely to purchase the Wellness Tourism Package.")
