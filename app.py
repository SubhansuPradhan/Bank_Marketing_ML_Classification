import streamlit as st 
import pandas as pd 
import json

from pathlib import Path
from src.predict import predict_subscription

ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(
    page_title= "Bank Marketing Prediction",
    page_icon= "🏦",
    layout="wide"
)

st.markdown("""
<style>
    [data-testid="stAppViewContainer"] {
        background-image: url("https://img.magnific.com/free-vector/digital-glowing-technology-lines-with-metwork-wire-mesh_1017-28404.jpg?semt=ais_hybrid&w=740&q=80");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
    }
    h1{
        color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)

st.sidebar.title("🏦 Bank ML System")

st.sidebar.write(
    "Machine Learning Based "
    "Bank Subscription Prediction"
)

st.sidebar.divider()

st.sidebar.info(
    "This application predict wheather "
    "a customer may subscribe to a term deposit."
)

st.markdown('''<h1 style="color:#ffffff;">
Bank Marketing Subscription Prediction</h1>''', 
unsafe_allow_html=True)

st.markdown('''<p style="color:#ffffff;">
Enter customer deatils below to the predict 
the likelihood of subscribing to a term diposit.</p>''',
unsafe_allow_html=True)

st.divider()

st.markdown('''<h3 style="color:#ffffff;">
Customer Information</h3>''', 
unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=35
    )

    job = st.selectbox(
        "Job",
        [
        "admin.", "blue-collar", "entrepreneur", "housemaid",
        "management", "retired", "self-employed", "services",
        "student", "technician", "unemployed"
        ]
    )

    marital = st.selectbox(
        "Marital Status",
        ["married", "single", "divorced"]
    )

    education = st.selectbox(
        "Education",
        ["primary", "secondary", "tertiary", "unknown"]
    )

with col2:
    default = st.selectbox(
        "Credit in Default?",
        ["yes", "no"]
    ) 

    balance = st.number_input(
        "Account Balance",
        value = 1000
    )

    housing = st.selectbox(
        "Housing Loan?",
        ["yes", "no"]
    )

    loan = st.selectbox(
        "Personal Loan?",
        ["yes", "no"]
    )

with col3:
    contact = st.selectbox(
        "Contact Type",
        ["cellular", "telephone", "unknown"]
    )

    day_of_week = st.number_input(
        "Last Contact Day",
        min_value=1,
        max_value=31,
        value=15
    )

    month = st.selectbox(
        "Month",
        [
        "apr", "aug", "dec", "feb", "jan", "jul",
        "jun", "mar", "may", "nov", "oct", "sep"
        ]
    )

st.divider()

st.markdown('''<h3 style="color:#ffffff;">
Campaign Information</h3>''', 
unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    campaign = st.number_input(
        "Contacts in Current Campaign",
        min_value=1,
        value = 2
    )

with col2:
    pdays = st.number_input(
        "Days Since Previous Contact (-1 if never contacted)",
        min_value=-1,
        value=-1
    )

with col3:
    previous = st.number_input(
        "Previous Contact",
        min_value=0,
        value=0
    )

poutcome = st.selectbox(
    "Previous Campaign Outcome",
    ["success", "failure", "unknown", "other"] 
)

st.divider()

if st.button(
    "Predict Subscription",
    type = "primary",
    use_container_width=True):

    customer_data = {
        "age": age,
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "balance": balance,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "day": day_of_week,
        "month": month,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous,
        "poutcome": poutcome 
    }

    try:
        result, probability = predict_subscription(customer_data)

        st.markdown('''<h3 style="color:#ffffff;">
                    Prediction Results:</h3>''', 
                    unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)

        with col1:
            if result == "Yes":
                st.success("Customer is Predicted to Subscribe!")
            else:
                st.warning("Customer is Predicted Not to Subscribe!")

        with col2: 
            st.metric(
                "Subscription Probability",
                f"{probability * 100:.2f}%"
            )

    except Exception as e:
        st.error(f"An error occurred: {e}")    

st.divider()

st.markdown('''<p style="color:#ffffff;">
"Developed using Python, Scikit-Learn and Streamlit."</p>''',
unsafe_allow_html=True)
