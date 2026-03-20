# 🚢 Titanic Survival Predictor

A machine learning web application that predicts whether a Titanic passenger would have survived, deployed using Flask and Docker.

## 📋 Project Overview

This project covers a full ML pipeline:
- Exploratory Data Analysis (EDA) on the Titanic dataset
- Training a Random Forest classification model
- Wrapping the model in a Flask web API
- Containerizing with Docker and deploying to a remote server

## 📁 Project Structure

ml-docker-project/
├── data/                  # Titanic dataset (train.csv, test.csv)
├── templates/
│   └── index.html         # Frontend web UI
├── notebook.ipynb         # EDA and data exploration
├── train.py               # Model training script
├── app.py                 # Flask API
├── model.pkl              # Trained Random Forest model
├── requirements.txt       # Python dependencies
└── Dockerfile             # Docker container config


## 🛠️ Tech Stack

- **Python 3.9**
- **scikit-learn** — Random Forest Classifier
- **Flask** — Web API
- **Docker** — Containerization
- **Kaggle Titanic Dataset**

## 🚀 How to Run Locally

### 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/ml-docker-project.git
cd ml-docker-project

### 2. Install dependencies
pip install -r requirements.txt

### 3. Train the model
python train.py

### 4. Run the Flask app
python app.py

### 5. Visit in browser
http://localhost:5000


## 🐳 Run with Docker

# Build the image
docker build -t ml-lab:v1 .

# Run the container
docker run -p 5000:5000 ml-lab:v1

# Visit in browser
http://localhost:5000


## 🔍 Model Details

| Item | Detail |
|---|---|
| Dataset | Kaggle Titanic |
| Algorithm | Random Forest Classifier |
| Features | Pclass, Sex, Age, SibSp, Parch, Fare, Embarked |
| Accuracy | ~82% on validation set |

## 📊 Key EDA Findings

- **Female passengers** had significantly higher survival rates
- **1st class passengers** survived at much higher rates than 3rd class
- **Age** played a role — children had higher priority
- **Fare** correlates with class and survival

## 🌐 Live Demo

Deployed on university server: `http://192.41.170.112:6687`