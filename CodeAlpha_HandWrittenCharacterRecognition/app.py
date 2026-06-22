import streamlit as st
import numpy as np
import cv2
from PIL import Image
from streamlit_drawable_canvas import st_canvas
import pandas as pd
import os

from predict import CharacterPredictor
from utils import save_prediction_history, load_prediction_history

# Set page config
st.set_page_config(
    page_title="Handwritten Character Recognition",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern look
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        font-size: 16px;
        font-weight: bold;
        border: none;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background-color: #45a049;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    .result-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        margin-top: 20px;
    }
    .predicted-char {
        font-size: 72px;
        font-weight: bold;
        color: #2c3e50;
        margin: 10px 0;
    }
    .confidence {
        font-size: 24px;
        color: #7f8c8d;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_predictor():
    return CharacterPredictor()

def main():
    st.title("✍️ Handwritten Character Recognition System")
    st.markdown("Recognize handwritten digits (0-9) and alphabets (A-Z) using Deep Learning.")
    
    predictor = load_predictor()
    
    if predictor.model is None:
        st.error("Model not found! Please train the model first by running `python train.py`.")
        st.warning("The application cannot proceed without a trained model. Open your terminal and run `python train.py`.")
        return

    st.sidebar.title("Navigation")
    app_mode = st.sidebar.radio("Choose Input Method", ["Upload Image", "Draw on Canvas", "View History"])
    
    if app_mode == "Upload Image":
        st.header("Upload an Image")
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Uploaded Image")
                image = Image.open(uploaded_file)
                st.image(image, use_column_width=True)
                
            with col2:
                st.subheader("Prediction")
                if st.button("Predict Character", key="predict_upload"):
                    # Convert PIL image to OpenCV format
                    img_array = np.array(image.convert('RGB'))
                    # Predict
                    char, conf = predictor.predict(img_array)
                    
                    # Save history
                    save_prediction_history(uploaded_file.name, char, conf)
                    
                    # Display result card
                    st.markdown(f"""
                        <div class="result-card">
                            <h3>Predicted Character</h3>
                            <div class="predicted-char">{char}</div>
                            <div class="confidence">Confidence: {conf*100:.2f}%</div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    st.progress(float(conf))

    elif app_mode == "Draw on Canvas":
        st.header("Draw a Character")
        st.markdown("Draw a single digit or alphabet in the canvas below.")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Create a canvas component
            canvas_result = st_canvas(
                fill_color="black",  # Fixed fill color with some opacity
                stroke_width=20,
                stroke_color="white",
                background_color="black",
                height=280,
                width=280,
                drawing_mode="freedraw",
                key="canvas",
            )
            
        with col2:
            st.subheader("Prediction")
            if st.button("Predict Drawing", key="predict_canvas"):
                if canvas_result.image_data is not None:
                    # Canvas returns RGBA image
                    img_array = canvas_result.image_data.astype(np.uint8)
                    
                    # Predict
                    char, conf = predictor.predict(img_array)
                    
                    # Save history
                    save_prediction_history("Canvas_Drawing", char, conf)
                    
                    # Display result card
                    st.markdown(f"""
                        <div class="result-card">
                            <h3>Predicted Character</h3>
                            <div class="predicted-char">{char}</div>
                            <div class="confidence">Confidence: {conf*100:.2f}%</div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    st.progress(float(conf))
                else:
                    st.warning("Please draw something on the canvas first.")

    elif app_mode == "View History":
        st.header("Prediction History")
        history_df = load_prediction_history()
        
        if history_df.empty:
            st.info("No predictions made yet.")
        else:
            # Show latest predictions first
            st.dataframe(history_df.iloc[::-1].reset_index(drop=True), use_container_width=True)
            
            if st.button("Clear History"):
                if os.path.exists('results/history.csv'):
                    os.remove('results/history.csv')
                st.success("History cleared!")
                st.rerun()

if __name__ == '__main__':
    main()
