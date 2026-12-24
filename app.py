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

st.markdown('<h1 style="color:#ffffff;">Bank Marketing Subscription Prediction</h1>', unsafe_allow_html=True)

st.write(
    "Enter customer deatils below to the predict "
    "the likelihood of subscribing to a term diposit."
)

st.divider()

