from predict import predict_image

label, confidence = predict_image("sample_images/dataset-card (2).jpeg")

print("--------------------------------")
print("Prediction :", label)
print(f"Confidence : {confidence:.2f}%")
print("--------------------------------")