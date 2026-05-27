# Hyper-Personalized Banking Recommendation Engine

Built an end-to-end AI-powered recommendation system for the retail banking sector to replace generic marketing campaigns with intelligent, customer-specific product recommendations. The system analyzes customer demographics, financial stability, relationship history, and real-time behavioral activity to predict customer engagement levels and recommend the most relevant banking products with probability scores.

The project combines Machine Learning, Recommendation Systems, and Production Deployment into a complete business-ready solution.

### Key Features

* Customer engagement prediction using Classification models
* Product recommendation engine using XGBoost probability scoring
* Customer segmentation using K-Means clustering
* Real-time recommendation API built with FastAPI
* Interactive business dashboard developed with Streamlit
* Data leakage prevention for realistic model generalization
* Automated top-product recommendation generation

### Tech Stack

* Python
* Scikit-learn
* XGBoost
* Pandas & NumPy
* FastAPI
* Streamlit
* Joblib/Pickle

### Machine Learning Workflow

* Performed customer segmentation using K-Means clustering
* Built engagement classification models using Logistic Regression, Random Forest, and XGBoost
* Developed a multi-class recommendation engine using XGBoost `multi:softprob`
* Prevented data leakage by removing derived behavioral metrics during training
* Generated ranked product recommendations based on probability estimations

### Business Impact

* Improves customer retention through personalized engagement
* Reduces irrelevant marketing campaigns
* Helps banks identify churn-risk customers proactively
* Enables intelligent cross-selling and upselling
* Simulates a real-world production-grade banking AI system

### Deployment Architecture

* FastAPI backend serving real-time recommendation endpoints
* Streamlit dashboard for relationship managers and business users
* Integrated ML pipelines with live input validation and prediction serving

### Example Use Cases

* Personalized credit card and loan recommendations
* Churn-risk detection
* High-value customer targeting
* Smart financial product cross-selling
* Customer engagement monitoring
