from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np

app = Flask(__name__)

# Load model once at startup
model = joblib.load('model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    features = np.array([[
        data['Pclass'],
        data['Sex'],       # 0 = male, 1 = female
        data['Age'],
        data['SibSp'],
        data['Parch'],
        data['Fare'],
        data['Embarked']   # S=0, C=1, Q=2
    ]])

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]

    return jsonify({
        'survived': int(prediction),
        'survival_probability': round(float(probability), 4),
        'result': 'Survived ✅' if prediction == 1 else 'Did not survive ❌'
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)