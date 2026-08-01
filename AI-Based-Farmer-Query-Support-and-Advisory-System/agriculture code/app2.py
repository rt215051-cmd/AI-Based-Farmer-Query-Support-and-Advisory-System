import gradio as gr
import pickle
import pandas as pd

# ----------------------------
# Load saved components
# ----------------------------
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
le = pickle.load(open("label_encoder.pkl", "rb"))

# ✅ AUTO-GET CORRECT FEATURES
feature_names = list(scaler.feature_names_in_)

# ----------------------------
# Prediction Function
# ----------------------------
def predict_crop_health(*inputs):
    
    input_df = pd.DataFrame([inputs], columns=feature_names)
    
    # Encode if Crop_Type exists
    if "Crop_Type" in input_df.columns:
        input_df["Crop_Type"] = le.transform(input_df["Crop_Type"])
    
    # Scale
    input_scaled = scaler.transform(input_df)
    
    # Predict
    prediction = model.predict(input_scaled)[0]
    
    return "🌱 Healthy Crop" if prediction == 1 else "⚠️ Unhealthy Crop"

# ----------------------------
# Dynamic UI (AUTO FIXED)
# ----------------------------
inputs = []

for col in feature_names:
    if col == "Crop_Type":
        inputs.append(gr.Dropdown(["Wheat", "Rice", "Maize"], label=col))
    else:
        inputs.append(gr.Number(label=col))

# ----------------------------
# Interface
# ----------------------------
interface = gr.Interface(
    fn=predict_crop_health,
    inputs=inputs,
    outputs="text",
    title="🌾 Crop Health Prediction System (Fixed)",
    description="Uses correct training features automatically"
)

interface.launch(debug=True)