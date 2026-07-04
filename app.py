from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("student_model.pkl")

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Student Performance Prediction API is running!"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        features = np.array([[
            data["Hours_Studied"],
            data["Attendance"],
            data["Previous_Scores"],
            data["Sleep_Hours"],
            data["Practice_Papers"]
        ]])

        prediction = model.predict(features)

        return jsonify({
            "Predicted_Performance": round(float(prediction[0]), 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
