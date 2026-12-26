# Predictive Analytics Using Historical Data

## Project Overview

Predictive Analytics Using Historical Data is a Machine Learning project that analyses historical sales records and forecasts future sales trends using Linear Regression.

The project demonstrates data preprocessing, exploratory data analysis, predictive modelling, model evaluation, and interactive data visualization.

## Objectives

- Analyse historical sales data.
- Clean and preprocess datasets.
- Identify sales trends and patterns.
- Build a Linear Regression prediction model.
- Forecast future sales for the next six months.
- Evaluate model performance.
- Visualize actual and predicted sales.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Joblib

## Project Structure

```text
Predictive-Analytics/
│
├── dataset/
│   ├── monthly_sales.csv
│   ├── cleaned_sales.csv
│   └── future_sales_predictions.csv
│
├── model/
│   └── sales_model.pkl
│
├── data_preprocessing.py
├── exploratory_analysis.py
├── train_model.py
├── visualize_predictions.py
├── app.py
├── requirements.txt
└── README.md
```

## Project Workflow

1. Data Collection – Created historical monthly sales data.
2. Data Preprocessing – Handled missing values, duplicates, and date formatting.
3. Exploratory Data Analysis – Analysed sales statistics and visualized trends.
4. Model Training – Applied Linear Regression.
5. Model Evaluation – Evaluated performance using MAE, RMSE, and R² score on chronological test data.
6. Future Forecasting – Predicted sales for the next six months.
7. Dashboard Development – Built an interactive Streamlit dashboard.

## Model Evaluation

The model performance is measured using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

## Dashboard Features

- Historical sales analysis
- Sales overview metrics
- Actual vs predicted sales visualization
- Six-month future sales forecast
- Model performance evaluation
- CSV download functionality

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/ememarj2007/Predictive-Analytics.git
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the dashboard

```bash
streamlit run app.py
```

## Expected Outcome

The project demonstrates how Machine Learning can be used to analyse historical information, identify trends, and forecast future business performance.

## Future Enhancements

- Implement advanced time-series forecasting models.
- Add seasonal trend analysis.
- Support user-uploaded datasets.
- Add interactive date filters.
- Improve prediction accuracy with larger real-world datasets.

## Author

Developed as a Data Science and Predictive Analytics project.