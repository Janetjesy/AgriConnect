# AgriConnect AI: Precision Crop Recommendation

AgriConnect is a mobile-first AgriTech solution designed to help small-scale farmers in Kenya make data-driven decisions. By analyzing soil nutrients and climate conditions, the application recommends the most suitable crop to plant to maximize yield and sustainability.

## Features
* **AI-Driven Recommendations:** Uses a Neural Network (TensorFlow) to predict 22 different crop types.
* **Safety Gate:** Built-in data validation for soil pH, rainfall, and nutrient levels.
* **Success Tips:** Provides actionable agricultural advice for every recommendation.
* **Mobile-Friendly UI:** Built with Gradio for easy access on smartphones.

## Tech Stack
* **Language:** Python
* **ML Framework:** TensorFlow / Keras
* **Data Handling:** Pandas, NumPy, Scikit-Learn
* **Interface:** Gradio

## Project Structure
```text
AgriConnect/
├── app.py               # Main Gradio application logic
├── agri_connect_model.keras  # Trained Neural Network model
├── scaler.pkl           # Feature scaling parameters
├── encoder.pkl          # Label encoding keys
└── requirements.txt     # List of dependencies
```

## Installation & Usage
1. Clone the repository:
   `git clone https://github.com/YOUR_USERNAME/AgriConnect.git`
2. Install dependencies:
   `pip install -r requirements.txt`
3. Run the app:
   `python app.py`
```

---

