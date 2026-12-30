# Hospital Readmission Prediction

A machine learning project that predicts hospital readmission among diabetic patients using historical healthcare data.

## Project Overview

This academic project implements an end-to-end machine learning workflow, from data preprocessing and feature engineering to model training, hyperparameter tuning, and performance evaluation.

## Dataset

- Diabetes 130-US Hospitals (1999-2008)
- 101,766 original records
- 50 original features
- Binary classification: readmitted or not readmitted

Source: https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook
- Joblib

## Machine Learning Workflow

1. Data cleaning and missing value handling
2. Feature engineering and categorical encoding
3. Stratified train-validation-test split (70/20/10)
4. Model training and comparison
5. Hyperparameter tuning
6. Feature importance analysis
7. Final model evaluation

## Models

- Logistic Regression
- Decision Tree
- Random Forest

## Final Model Results

The selected model is a Random Forest classifier with 200 trees and a maximum depth of 15.

| Metric | Test Score |
|--------|------------|
| Accuracy | 64.26% |
| Precision | 65.14% |
| Recall | 48.29% |
| F1 Score | 55.47% |
| ROC-AUC | 69.41% |

## Project Structure

- hospital_readmission_training.ipynb: Training and evaluation workflow
- preprocessing.py: Data preprocessing functions
- requirements.txt: Python dependencies

## Getting Started

1. Install the dependencies using `pip install -r requirements.txt`.
2. Download the dataset from the linked source.
3. Place `diabetic_data.csv` in the project directory.
4. Open the training notebook and run all cells.

The trained model is generated locally and is not included in the repository.

## Limitations

The project is intended for academic purposes, not clinical use. Future improvements include patient-level data splitting, fitting preprocessing transformations on training data only, and improving recall.

## Contributors

- Sujood Totah
- Raneen Kharma

Academic Machine Learning Project | July 2026
