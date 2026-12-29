# Semiconductor Manufacturing Yield Prediction

**Data Science Capstone Project – 2**

## Project Overview

This project uses machine learning techniques to predict the Pass/Fail outcome of semiconductor manufacturing processes using sensor data.

The objective is to analyze manufacturing sensor measurements, prepare the dataset, and build machine learning models to identify potential manufacturing failures.

## Dataset

The project uses semiconductor manufacturing sensor data.

- Original dataset: `dataset/signal-data.csv`
- Processed dataset: `data_processed/cleaned_signal_data.csv`
- Original dataset shape: 1,567 rows and 592 columns.
- Final cleaned dataset shape: 1,567 rows and 442 columns.
- Target classes:
  - `-1`: Pass
  - `1`: Fail

The dataset contains missing values and an imbalanced target distribution, which are considered during data preparation and model development.

## Project Workflow

1. Data cleaning and missing-value treatment.
2. Exploratory data analysis.
3. Data preprocessing and class imbalance handling.
4. Feature selection.
5. Machine learning model development and evaluation.
6. Comparison of model results.

## Notebooks

| Notebook | Description |
|---|---|
| `01_Data_Cleaning.ipynb` | Data cleaning and missing-value treatment |
| `02_Logistic_Regression.ipynb` | Logistic Regression model development and evaluation |
| `03_Data_Exploration_EDA.ipynb` | Exploratory data analysis |
| `04_SVM_Preprocessing.ipynb` | SVM preprocessing, training, and evaluation |
| `05_Feature_Selection_Naive_Bayes.ipynb` | Feature selection and Naive Bayes model |

The repository also contains the original project notebook.

## Repository Structure

```text
Semiconductor-Yield-Prediction/
│
├── dataset/
│   ├── signal-data.csv
│   └── README.md
│
├── data_processed/
│   └── cleaned_signal_data.csv
│
├── notebooks/
│   ├── 01_Data_Cleaning.ipynb
│   ├── 02_Logistic_Regression.ipynb
│   ├── 03_Data_Exploration_EDA.ipynb
│   ├── 04_SVM_Preprocessing.ipynb
│   ├── 05_Feature_Selection_Naive_Bayes.ipynb
│   └── README.md
│
├── models/
│   └── Saved machine learning models
│
├── results/
│   └── Model evaluation results and visualizations
│
├── reports/
│   └── Model evaluation reports
│
├── requirements.txt
└── README.md
```

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Imbalanced-learn
- Jupyter Notebook
- Joblib

## Installation

Install the required dependencies using:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebooks from the `notebooks/` folder.

## Model Evaluation

The models are evaluated using classification metrics such as:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

Special attention is given to identifying failed manufacturing samples because the dataset contains an imbalanced Pass/Fail distribution.

## Project Team

This project was completed as a group as part of the Corizo Data Science Internship – Capstone Project 2.