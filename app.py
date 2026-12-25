
import streamlit as st

from src.predict import predict_subscription


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Bank Marketing Prediction",
    page_icon="🏦",
    layout="wide"
)


# --------------------------------------------------
# 2. CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    [data-testid="stAppViewContainer"] {
        background-image: url(
            "https://img.magnific.com/free-vector/digital-glowing-technology-lines-with-metwork-wire-mesh_1017-28404.jpg?semt=ais_hybrid&w=740&q=80"
        );
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
    }

    h1, h2, h3, p, label {
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. SIDEBAR
# --------------------------------------------------

st.sidebar.title("🏦 Bank ML System")

st.sidebar.write(
    "Machine Learning Based Bank Subscription Prediction"
)

st.sidebar.divider()

st.sidebar.info(
    "This application predicts whether a customer "
    "may subscribe to a term deposit."
)


# --------------------------------------------------
# 4. MAIN HEADING
# --------------------------------------------------

st.title("Bank Marketing Subscription Prediction")

st.write(
    "Enter the customer's details below to predict "
    "the likelihood of subscribing to a term deposit."
)

st.divider()


# --------------------------------------------------
# 5. CUSTOMER INFORMATION
# --------------------------------------------------

st.subheader("Customer Information")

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
            "admin.",
            "blue-collar",
            "entrepreneur",
            "housemaid",
            "management",
            "retired",
            "self-employed",
            "services",
            "student",
            "technician",
            "unemployed",
            "unknown"
        ]
    )

    marital = st.selectbox(
        "Marital Status",
        [
            "married",
            "single",
            "divorced",
            "unknown"
        ]
    )

    education = st.selectbox(
        "Education",
        [
            "primary",
            "secondary",
            "tertiary",
            "unknown"
        ]
    )


with col2:

    default = st.selectbox(
        "Credit in Default?",
        ["yes", "no"]
    )

    balance = st.number_input(
        "Account Balance",
        value=1000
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
        [
            "cellular",
            "telephone",
            "unknown"
        ]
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
            "jan",
            "feb",
            "mar",
            "apr",
            "may",
            "jun",
            "jul",
            "aug",
            "sep",
            "oct",
            "nov",
            "dec"
        ]
    )


# --------------------------------------------------
# 6. CAMPAIGN INFORMATION
# --------------------------------------------------

st.divider()

st.subheader("Campaign Information")

col1, col2, col3 = st.columns(3)


with col1:

    campaign = st.number_input(
        "Contacts in Current Campaign",
        min_value=1,
        value=2
    )


with col2:

    pdays = st.number_input(
        "Days Since Previous Contact (-1 if never contacted)",
        min_value=-1,
        value=-1
    )


with col3:

    previous = st.number_input(
        "Number of Previous Contacts",
        min_value=0,
        value=0
    )


poutcome = st.selectbox(
    "Previous Campaign Outcome",
    [
        "success",
        "failure",
        "unknown",
        "other"
    ]
)


# --------------------------------------------------
# 7. PREDICTION
# --------------------------------------------------

st.divider()

if st.button(
    "Predict Subscription",
    type="primary",
    use_container_width=True
):

    # Input names must match the training dataset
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
        "day_of_week": day_of_week,
        "month": month,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous,
        "poutcome": poutcome
    }

    try:

        result, probability = predict_subscription(
            customer_data
        )

        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:

            if result == "Yes":
                st.success(
                    "Customer is predicted to subscribe!"
                )
            else:
                st.warning(
                    "Customer is predicted not to subscribe."
                )

        with col2:

            st.metric(
                "Subscription Probability",
                f"{probability * 100:.2f}%"
            )

        st.progress(float(probability))

        st.caption(
            "Probability is the model's estimated probability "
            "for the 'Yes' class, not a guarantee of subscription."
        )

    except Exception as error:

        st.error(
            f"An error occurred: {error}"
        )


# --------------------------------------------------
# 8. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Developed using Python, Scikit-learn and Streamlit."
)
