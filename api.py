from flask import Flask, request, jsonify
from predict import predict_image
import tempfile

app = Flask(__name__)

@app.route("/")
def home():
    return "Brain Tumor Detection API is Running!"

@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp:
        file.save(temp.name)

        label, confidence = predict_image(temp.name)

    return jsonify({
        "prediction": label,
        "confidence": round(confidence, 2)
    })

if __name__ == "__main__":
    app.run(debug=False)