import pickle
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS 
app = Flask(__name__)
CORS(app)
model = pickle.load(open("credit.pkl","rb"))
scaler = pickle.load(open("scaller.pkl","rb"))
feature_order=pickle.load(open('feature_order.pkl','rb'))
@app.route("/")
def home():
    return "Credit Default Prediction API is running"

@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    features = np.array(data["features"]).reshape(1,-1)

    features = scaler.transform(features)
    print("received features:",features)
    proba = model.predict_proba(features)[0][1]
    print("Default probability:",proba)
    threshold = 0.25
    prediction = 1 if proba >= threshold else 0

    return jsonify({
        "prediction": prediction,
        "probability": float(proba)
    })

if __name__ == "__main__":
    app.run(host ="0.0.0.0",port=10000)