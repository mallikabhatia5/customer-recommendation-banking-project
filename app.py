import streamlit as st
import requests

st.set_page_config(page_title="Bank Personalization Engine", layout="wide")

st.title("🏦 Smart Banking Customer Personalization Portal")
st.markdown("Enter client traits below to evaluate their engagement behavior tiers and rank personalized product offerings.")

# Layout Columns for inputs
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Demographics")
    age = st.slider("Customer Age", 18, 90, 35)
    gender = st.selectbox("Gender Orientation", ["Male", "Female"])
    city = st.selectbox("Metropolitan Territory", ["Pune", "Delhi", "Hyderabad", "Mumbai", "Bangalore", "Kolkata", "Chennai"])
    occupation = st.selectbox("Professional Occupation Status", ["Salaried", "Business", "Retired"])
    annual_income = st.number_input("Annualized Income ($)", value=850000)

with col2:
    st.subheader("Account Portfolio Metrics")
    account_type = st.selectbox("Account Categorization Type", ["Savings", "Current"])
    credit_score = st.slider("Bureau Credit Score Rating", 300, 850, 710)
    tenure_months = st.number_input("Relationship Tenure (Months)", value=24)
    avg_balance = st.number_input("Average Book Ledger Balance ($)", value=150000)

with col3:
    st.subheader("Transactional Behavior")
    transaction_amount = st.number_input("Last Invoice Activity Amount ($)", value=5000)
    transaction_type = st.selectbox("Preferred Clearing Channel", ["UPI", "Card", "Mobile Banking", "Cash"])
    merchant_category = st.selectbox("Primary Merchant Outlet Industry", ["Shopping", "Travel", "Electronics", "Grocery"])
    app_login_count = st.slider("Monthly Portal Session Logins", 0, 300, 25)
    complaints_count = st.slider("Customer Tickets/Complaints Issued", 0, 20, 0)
    support_calls = st.slider("Support Helpline Interactions", 0, 50, 2)

st.markdown("---")

if st.button("Generate Optimization Recommendation Profile", type="primary"):
    # Group inputs into payload matching Pydantic class setup
    payload = {
        "age": age, "gender": gender, "city": city, "occupation": occupation,
        "annual_income": float(annual_income), "account_type": account_type,
        "credit_score": credit_score, "tenure_months": tenure_months,
        "transaction_amount": float(transaction_amount), "transaction_type": transaction_type,
        "merchant_category": merchant_category, "avg_balance": float(avg_balance),
        "app_login_count": app_login_count, "complaints_count": complaints_count,
        "support_calls": support_calls
    }
    
    # Request backend evaluation
    try:
        response = requests.post("http://127.0.0.1:8000/recommend", json=payload)
        
        if response.status_code == 200:
            result = response.json()
            
            # Draw Output Blocks
            res_col1, res_col2 = st.columns(2)
            
            with res_col1:
                st.metric(label="Predicted User Engagement Level Tier", value=result["predicted_engagement_level"])
                
            with res_col2:
                st.subheader("🎯 Targeted Recommended Products Strategy")
                for index, item in enumerate(result["top_product_recommendations"], 1):
                    percentage = item["purchase_probability"] * 100
                    st.write(f"**{index}. {item['product']}**")
                    st.progress(item["purchase_probability"])
                    st.caption(f"Inference Model Prediction Confidence Metric: {percentage:.2f}%")
        else:
            st.error(f"Backend Server Processing error codes found: {response.text}")
            
    except Exception as connection_error:
        st.error(f"Failed to communicate with active backend server runtime loop: {connection_error}")