# 📊 Rossmann Sales Forecasting App

An end-to-end Machine Learning project that predicts daily store sales for Rossmann stores.  
The model is trained using the Rossmann Store Sales dataset and deployed using Streamlit.

---

## 📌 Project Overview

This project predicts daily sales based on:

- Store ID
- Day of Week
- Promo
- School Holiday
- Competition Distance
- Year
- Month
- Day
- Lag Features (Previous Day Sales)
- Rolling Mean Features
- Competition Open Duration
- Promo Duration

It follows a complete Data Science workflow:
- Data Cleaning
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Log Transformation of Target
- Model Training
- Hyperparameter Tuning
- Model Evaluation
- Model Saving
- Web App Deployment

---

## 🧠 Problem Statement

Retail stores experience fluctuations in daily sales due to:

- Promotions
- Competition
- Seasonal effects
- Holidays

Accurate sales forecasting helps:
- Inventory planning
- Staff scheduling
- Revenue optimization
- Business strategy planning

The goal is to predict daily `Sales` for each store.

---

## ⚙️ Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- Joblib
- Streamlit

---

## 📊 Model Used

### 1️⃣ Random Forest Regressor (Final Model)

Target Variable Transformation:
- Applied `log1p()` transformation to handle skewness.

Evaluation Metrics:

- RMSE (log scale): 0.16
- R² Score: 0.85

After converting back to original scale:
- RMSE ≈ 1000 (approx)

Random Forest was selected due to:
- Strong performance
- Robust handling of non-linearity
- Good generalization ability

---

## 💾 Model Saving

The trained model is saved using:

```python
joblib.dump(final_model, "models/sales_forecasting_model.pkl")
```

---

## 🚀 How to Run the Project Locally

### 1️⃣ Clone the Repository

```
git clone <your-repo-link>
cd sales_forecasting_project
```

### 2️⃣ Create and Activate Virtual Environment

```
conda create -n sales_env python=3.10
conda activate sales_env
```

### 3️⃣ Install Requirements

```
pip install -r requirements.txt
```

### 4️⃣ Run the Streamlit App

```
streamlit run application.py
```

App will open at:
```
http://localhost:8501
```

---

## 🌐 App Features

- User-friendly input interface
- Store-level prediction
- Real-time sales forecasting
- Log-transformed prediction converted back to actual sales
- Clean UI using Streamlit

---

## 📂 Project Structure

```
sales_forecasting_project/
│
├── data/
├── models/
│   └── sales_forecasting_model.pkl
├── notebooks/
│   └── sales_model_training.ipynb
├── application.py
├── requirements.txt
└── README.md
```

---

## 📈 Future Improvements

- XGBoost / LightGBM comparison
- Advanced Time Series models (Prophet / ARIMA)
- Feature importance visualization
- Cross-validation pipeline
- Deployment on Streamlit Cloud
- Docker containerization

---

## 👩‍💻 Author

Maitreyee  
Data Analyst | Aspiring Data Scientist  

---

## ⭐ If you like this project

Give it a ⭐ on GitHub!
