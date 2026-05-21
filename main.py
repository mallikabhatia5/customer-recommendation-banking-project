from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib

app = FastAPI(
    title="Bank Customer Personalization API",
    description="Aligned pipeline for real-time engagement and product prediction.",
    version="1.1"
)

# 1. Load Pre-trained Model Assets Safely
try:
    # Engagement Classifier Assets
    engagement_model = joblib.load('engagement_model.pkl')
    engagement_scaler = joblib.load('engagement_scaler.pkl')
    engagement_features = joblib.load('engagement_feature_columns.pkl')
    
    # Recommendation Probability Assets
    recommendation_model = joblib.load('product_recommendation_model.pkl')
    recommendation_scaler = joblib.load('proba_scaler.pkl')
    recommendation_features = joblib.load('proba_feature_columns.pkl')
    product_mapping = joblib.load('id_to_product_mapping.pkl')
    
    # Target inverse map for Engagement: 0->Medium, 1->Low, 2->High
    engagement_labels = {0: 'Medium', 1: 'Low', 2: 'High'}
    print("🚀 All ML models and scalers loaded successfully!")
    
except Exception as e:
    print(f"❌ Error loading model artifacts: {e}")

# 2. Define Strict Data Request Schema
class CustomerProfileInput(BaseModel):
    age: int
    gender: str          
    city: str            
    occupation: str      
    annual_income: float
    account_type: str    
    credit_score: int
    tenure_months: int
    transaction_amount: float
    transaction_type: str 
    merchant_category: str 
    avg_balance: float
    app_login_count: int
    complaints_count: int
    support_calls: int

# 3. CRITICAL PIPELINE FIX: Dynamic Feature Alignment Function
def align_and_scale_features(input_dict: dict, trained_columns: list, scaler_asset):
    # Convert incoming dict into a single-row DataFrame
    df_single = pd.DataFrame([input_dict])
    
    # Perform One-Hot Encoding to match training preprocessing steps
    df_encoded = pd.get_dummies(df_single)
    
    # Loop through and explicitly build every column the model saw during training
    for col in trained_columns:
        if col not in df_encoded.columns:
            df_encoded[col] = 0  # Fill alternative categories with zero
            
    # Reorder columns to ensure mathematical vectors are in perfect alignment
    df_aligned = df_encoded[trained_columns]
    
    # Run the aligned dataframe through the designated scaler
    scaled_features = scaler_asset.transform(df_aligned)
    return scaled_features

# 4. Process Endpoint
@app.post("/recommend")
def predict_and_recommend(profile: CustomerProfileInput):
    input_data = profile.model_dump()
    
    try:
        # Step A: Align and Process Engagement Level
        scaled_eng = align_and_scale_features(input_data, engagement_features, engagement_scaler)
        engagement_pred_idx = int(engagement_model.predict(scaled_eng)[0])
        engagement_result = engagement_labels[engagement_pred_idx]
        
        # Step B: Align and Process Multi-Class Product Recommendation Probabilities
        scaled_rec = align_and_scale_features(input_data, recommendation_features, recommendation_scaler)
        product_probabilities = recommendation_model.predict_proba(scaled_rec)[0]
        
        # Map indices to explicit product descriptions
        recommendations = []
        for idx, probability in enumerate(product_probabilities):
            recommendations.append({
                "product": product_mapping[idx],
                "purchase_probability": round(float(probability), 4)
            })
            
        # Sort values descending based on probability metric
        recommendations = sorted(recommendations, key=lambda x: x['purchase_probability'], reverse=True)
        
        return {
            "status": "success",
            "predicted_engagement_level": engagement_result,
            "top_product_recommendations": recommendations[:2]
        }
        
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Inference Failure: {str(error)}")

@app.get("/")
def check_health():
    return {"status": "online"}