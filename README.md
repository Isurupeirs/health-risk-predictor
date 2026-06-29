# 🩺 Health Risk Predictor

> **An AI-powered machine learning web application that predicts diabetes risk based on lifestyle and clinical health indicators.**

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-Model-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-red)
![License](https://img.shields.io/badge/Status-Academic_Project-success)

---

## 📖 Overview

The **Health Risk Predictor** is an end-to-end machine learning project developed as part of my undergraduate studies in **AI Software Engineering**.

The application analyzes lifestyle and clinical health information to estimate an individual's likelihood of developing diabetes. The project demonstrates the complete machine learning workflow, from data preprocessing and feature engineering to model training, evaluation, and deployment through an interactive web interface.

---

## 🎯 Project Objectives

* Build a reliable diabetes risk prediction model
* Compare multiple machine learning algorithms
* Evaluate model performance using industry-standard metrics
* Deploy the trained model through a user-friendly web application
* Demonstrate practical AI and software engineering skills

---

## ✨ Features

* 🔍 Diabetes risk prediction
* 📊 Data preprocessing and feature engineering
* 🤖 Multiple machine learning models evaluated
* ⚡ Real-time predictions
* 🌐 Interactive Streamlit web application
* 📈 Comprehensive model performance analysis

---

## 🛠️ Technology Stack

### Programming Languages & Libraries

* Python
* Pandas
* NumPy
* Scikit-learn

### Machine Learning Models

* Logistic Regression
* Random Forest Classifier
* XGBoost Classifier ⭐
* Neural Network

### Deployment

* Streamlit

### Dataset

* PIMA Indians Diabetes Dataset (UCI Machine Learning Repository)

---

## 🔄 Machine Learning Pipeline

### 1. Data Collection & Preprocessing

* Data cleaning
* Missing value imputation
* Outlier detection and removal
* Data validation

### 2. Feature Engineering

* Feature selection
* Data transformation
* Feature scaling and normalization

### 3. Model Development

The following models were trained and evaluated:

* Logistic Regression
* Random Forest
* XGBoost
* Neural Network

### 4. Model Evaluation

Performance was assessed using:

* Accuracy
* Precision
* Recall
* F1-Score
* ROC-AUC Score

### 5. Deployment

* Model integration with Streamlit
* Real-time prediction interface
* User-friendly web application

---

## 📊 Project Architecture

```text
Dataset
   ↓
Data Preprocessing
   ↓
Feature Engineering
   ↓
Model Training
   ↓
Model Evaluation
   ↓
Best Model Selection (XGBoost)
   ↓
Streamlit Web Application
   ↓
User Prediction
```

---

## 🚀 Installation

### Clone the Repository

```bash
git clone https://github.com/yourusername/health-risk-predictor.git
cd health-risk-predictor
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Application

```bash
streamlit run app.py
```

---

## 📁 Project Structure

```text
health-risk-predictor/
│
├── data/
│   └── diabetes.csv
│
├── models/
│   └── xgboost_model.pkl
│
├── notebooks/
│   └── model_training.ipynb
│
├── app.py
├── requirements.txt
├── README.md
└── LICENSE
```

---

## 📈 Results

The models were compared using multiple evaluation metrics, with **XGBoost** achieving the strongest overall performance and selected as the final deployment model.

Key evaluation metrics included:

* High ROC-AUC score
* Strong precision and recall balance
* Improved prediction accuracy compared to baseline models

---

## 🎓 Academic Context

This project was completed as part of an undergraduate **AI Software Engineering** program and showcases practical experience in:

* Machine Learning
* Data Analytics
* Feature Engineering
* Model Evaluation
* Software Development
* AI Deployment

---

## 👨‍💻 Author

### Isuru Peiris

**Aspiring AI Software Engineer**


---

⭐ If you found this project interesting, consider giving the repository a star.
