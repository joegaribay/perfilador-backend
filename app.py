
from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Cargar modelos
rf = joblib.load("models/random_forest.pkl")
xgb = joblib.load("models/xgboost.pkl")
lgb = joblib.load("models/lightgbm.pkl")

def predict_profile(data):
    preds = [rf.predict([data])[0], xgb.predict([data])[0], lgb.predict([data])[0]]
    return max(set(preds), key=preds.count)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    input_data = data.get("answers", [])
    if not input_data or len(input_data) != 18:
        return jsonify({"error": "Debes enviar una lista de 18 respuestas codificadas numéricamente."}), 400
    prediction = predict_profile(input_data)
    return jsonify({"perfil": prediction})

if __name__ == "__main__":
    app.run()
