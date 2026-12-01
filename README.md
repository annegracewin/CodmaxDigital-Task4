# House Price Prediction System

An end-to-end machine-learning application that estimates house prices from property features. It uses **Python, Pandas, NumPy, Scikit-learn, and Streamlit**.

## Features

- Housing data loading and exploration
- Numeric and categorical feature preprocessing
- Linear Regression model training and evaluation
- Model saving and loading with Joblib
- Interactive Streamlit interface for predictions
- Estimated price and price per square foot
- Model metrics: R², MAE, and RMSE

## Project structure

```text
House_Price_Prediction_System/
├── app.py
├── train_model.py
├── generate_dataset.py
├── requirements.txt
├── README.md
├── data/
│   └── housing.csv
└── models/
    └── (generated after training)
```

## Requirements

- Python 3.9 or newer
- Internet connection for installing Python packages

## Run on Windows

Open Command Prompt in this project folder and run:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

If the `housing.csv` file is missing, generate it first:

```bash
python generate_dataset.py
```

The app will open in your browser, usually at `http://localhost:8501`.

## Run in Google Colab

This project is designed to run locally or in a hosted Python environment. For Colab, install dependencies with:

```python
!pip install -r requirements.txt
!python train_model.py
```

To launch Streamlit from Colab, an external tunnel is required. For the simplest experience, run locally using the Windows instructions above.

## Dataset information

The included `data/housing.csv` contains 600 **synthetic sample records** created for educational use. It is not scraped from real property transactions and should not be used for actual property valuation or financial decisions.

Features:
- `area_sqft`: property area in square feet
- `bedrooms`: number of bedrooms
- `bathrooms`: number of bathrooms
- `age_years`: property age
- `location`: Urban, Suburban, or Rural
- `parking`: Yes or No
- `price`: sample price in Indian rupees

## Model workflow

1. Load the dataset with Pandas.
2. Separate input features and target price.
3. Split records into training and testing sets.
4. Standardize numeric columns and one-hot encode categorical columns.
5. Train a Linear Regression model.
6. Evaluate using R², Mean Absolute Error, and Root Mean Squared Error.
7. Save the full preprocessing/model pipeline using Joblib.
8. Load the saved model in Streamlit to make predictions.

## Important note

The model is a learning demonstration trained on synthetic data. Prediction quality on this sample does not indicate performance in a real housing market. For real-world use, replace the sample dataset with verified, representative local property data and retrain the model.
