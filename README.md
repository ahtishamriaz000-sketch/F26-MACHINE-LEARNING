# Employee Attrition Prediction using Machine Learning

A machine learning project that predicts which employees may leave a company, groups employees by income, and presents everything in an interactive **Streamlit** dashboard.

## Why This Project?

When a good employee suddenly resigns, the company loses time, money and skills. This project asks a simple question: can HR know about this risk early? Everyday HR data such as age, income and overtime can show early warning signs, so we built a system that learns from this data and predicts who may leave.

## Features

- **Data tab:** dataset preview and basic statistics.
- **Model tab:** Random Forest results (accuracy, precision, recall, confusion matrix) with an adjustable **risk threshold** slider.
- **Graphs tab:** attrition count and confusion matrix graphs.
- **Clustering tab:** K-Means groups (Low, Medium and High Income) with group statistics and attrition rate.
- **Prediction tab:** enter an employee's details, click **Predict**, and see the chance of that employee leaving.

## Dataset

[IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) (1,470 employees, 35 columns). The target column is `Attrition` (Yes = left, No = stayed).

## Methodology

1. Fill missing values (median for numbers, most common value for text).
2. Drop unnecessary columns: `EmployeeCount`, `Over18`, `StandardHours`, `EmployeeNumber`.
3. Encode text columns (Label Encoding for 2-value columns, One-Hot Encoding for the rest).
4. Split data 80% training and 20% testing (stratified).
5. Train a **Random Forest** (`class_weight='balanced'`) to predict attrition.
6. Use **K-Means** (3 clusters) on scaled data to group employees.
7. Save the trained model as `employee_attrition_model.pkl`.

## Results

Results on the 20% test set with a risk threshold of 0.30:

| Metric | Value |
|---|---|
| Accuracy | 81.97% |
| Precision (Attrition) | 41.67% |
| Recall (Attrition) | 31.91% |

The dataset is imbalanced (most employees stayed), so accuracy alone is misleading. Balancing the model and lowering the threshold improved recall from 8.51% to 31.91%, at the cost of some extra false alarms. Results may change slightly with different settings.

## Project Structure

```
ML-FINAL-PROJECT/
├── dashboard.py        # Full project code + Streamlit dashboard
├── requirements.txt    # Python libraries
├── README.md
└── WA_Fn-UseC_-HR-Employee-Attrition.csv   # Download from Kaggle
```

## How to Run

1. Install Python 3.11 or newer.
2. Download the dataset from the Kaggle link above and place it in the project folder.
3. Open `dashboard.py` and update the CSV path in **section 1 (Load Dataset)** to match your computer.
4. Install the libraries:

```bash
pip install -r requirements.txt
```

5. Start the dashboard:

```bash
python -m streamlit run dashboard.py
```

The app opens in your browser at `http://localhost:8501`.

## Tech Stack

Python, Pandas, Scikit-learn, Matplotlib, Seaborn, Streamlit, Joblib

## Limitations and Future Work

- The model still misses many employees who leave (recall is 31.91%).
- Try balancing methods such as SMOTE and other models.
- Connect the dashboard to real HR systems with live company data.
- The model is trained on a public dataset and should not be used for real HR decisions without proper validation.

## Author

**Ahtsham Riaz**
