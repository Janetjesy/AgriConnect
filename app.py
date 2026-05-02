import gradio as gr
import numpy as np
import tensorflow as tf
import pickle

CROP_ADVICE = {
    "rice": "Ensure the field has proper bunds to maintain water levels during the vegetative stage.",
    "maize": "Apply top-dressing nitrogenous fertilizer when the plant is knee-high for maximum yield.",
    "chickpea": "This crop is drought-tolerant! Avoid overwatering as it prefers well-drained soil.",
    "kidneybeans": "Ensure support poles are ready for climbing varieties to prevent soil-borne diseases.",
    "coffee": "Provide moderate shade and ensure your soil is rich in organic matter.",
    "jute": "Harvest during the flowering stage to get the best quality fiber.",
    "cotton": "Watch out for bollworms; early pest scouting is essential for this crop.",
    "apple": "Ensure the tree gets enough 'chilling hours' during the cold season to set fruit.",
    "banana": "Provide windbreaks to protect the large leaves and keep the soil consistently moist.",
    "pomegranate": "Prune regularly to encourage new growth and better fruit circulation.",
    "lentil": "Plant in firm, weed-free seedbeds for the best germination results.",
    "blackgram": "This is a great 'catch crop'—it helps fix nitrogen back into your soil!",
    "mungbean": "Harvest quickly once pods turn black to avoid shattering in the field.",
    "mothbeans": "One of the most heat-resistant legumes; ideal for very dry areas.",
    "pigeonpeas": "A deep-rooted crop that can withstand long dry spells; great for Eastlands.",
    "mango": "Avoid heavy irrigation during the flowering stage to prevent fruit drop.",
    "orange": "Monitor for citrus greening and ensure good zinc levels in the soil.",
    "papaya": "Ensure excellent drainage; 'wet feet' or standing water will kill the roots.",
    "grapes": "Requires consistent pruning and a strong trellis system for support.",
    "watermelon": "Needs plenty of space to vine and high temperatures during the ripening stage.",
    "muskmelon": "Avoid overhead watering to reduce the risk of leaf diseases.",
    "coconut": "Thrives in sandy soils with high humidity; keep the area around the base clear."
}

try:
    model = tf.keras.models.load_model('agri_connect_model.keras')
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('encoder.pkl', 'rb') as f:
        encoder = pickle.load(f)
except Exception as e:
    print(f"CRITICAL ERROR: Could not load assets. {e}")

def predict_crop(N, P, K, temp, hum, ph, rain):
    try:
        if ph < 0 or ph > 14:
            return "Error: Soil pH must be between 0 and 14."
        if rain < 0:
            return "Error: Rainfall cannot be negative."
        
        input_data = np.array([[N, P, K, temp, hum, ph, rain]])
        scaled_data = scaler.transform(input_data)
        
        probs = model.predict(scaled_data)
        idx = np.argmax(probs)
        
        crop_name = encoder.inverse_transform([idx])[0].lower()
        tip = CROP_ADVICE.get(crop_name, "Keep soil healthy and monitor for local pests.")
        
        return f"Recommended Crop: {crop_name.upper()}\n\n💡 Tip: {tip}"
    
    except Exception as e:
        return f"System Error: Unable to process request. ({str(e)})"

with gr.Blocks(title="AgriConnect AI") as demo:
    gr.Markdown("# 🇰🇪 AgriConnect AI")
    gr.Markdown("### Precision Crop Recommendation for Kenyan Farmers")
    
    with gr.Row():
        with gr.Column():
            n = gr.Slider(0, 140, label="Nitrogen (N)", value=50)
            p = gr.Slider(0, 145, label="Phosphorus (P)", value=50)
            k = gr.Slider(0, 205, label="Potassium (K)", value=50)
            ph = gr.Slider(0, 14, label="Soil pH", value=6.5)
        with gr.Column():
            temp = gr.Number(label="Temperature (°C)", value=25.0)
            hum = gr.Number(label="Humidity (%)", value=70.0)
            rain = gr.Number(label="Rainfall (mm)", value=100.0)
            
    btn = gr.Button("Get Recommendation", variant="primary")
    output = gr.Textbox(label="AgriConnect Result", lines=5)
    
    btn.click(fn=predict_crop, inputs=[n, p, k, temp, hum, ph, rain], outputs=output)

if __name__ == "__main__":
    demo.launch(share=True)