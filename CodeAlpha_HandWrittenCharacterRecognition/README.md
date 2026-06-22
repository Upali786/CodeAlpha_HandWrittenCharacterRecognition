# Handwritten Character Recognition System

This is a complete Deep Learning project that recognizes handwritten digits (0-9) and letters (A-Z) using a Convolutional Neural Network (CNN) built with TensorFlow/Keras. The project features a modern Streamlit web interface for real-time predictions via file upload or an interactive drawing canvas.

## Features
- **CNN Model:** Built with `Conv2D`, `MaxPooling2D`, `BatchNormalization`, and `Dropout` layers.
- **Datasets:** Combines MNIST (digits) and EMNIST Letters (alphabets) for a total of 36 classes.
- **Streamlit Web App:** Modern UI with two input methods:
  - Image Upload
  - Real-time Drawing Canvas
- **Robust Training:** Uses Data Augmentation, Early Stopping, and Model Checkpointing.
- **Evaluation:** Generates Accuracy/Loss plots, Confusion Matrix, and Classification Report.
- **Prediction History:** Saves and displays a history of predictions.

## Project Structure
```text
Handwritten_Character_Recognition/
│
├── dataset/               # Automatically created (cache for downloaded data)
├── models/                # Contains the trained model (.h5 file)
│   └── cnn_model.h5
├── results/               # Training plots, evaluation metrics, and prediction history
├── train.py               # Script to train the CNN model
├── predict.py             # Inference class module
├── app.py                 # Streamlit web application
├── utils.py               # Helper functions for data loading and preprocessing
├── requirements.txt       # Project dependencies
└── README.md              # Project documentation
```

## Installation

1. Ensure you have Python 3.8+ installed.
2. Clone or download this repository.
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Training the Model

Before running the web app, you need to train the model. The dataset will be downloaded automatically on the first run.
*(Note: Training might take some time depending on your hardware. Using a GPU is recommended.)*

```bash
python train.py
```

The script will:
- Download and preprocess the MNIST and EMNIST datasets.
- Train the model using Data Augmentation.
- Save the best model to `models/cnn_model.h5`.
- Save evaluation plots to the `results/` folder.

## Running the Web Application

After the model is trained and saved, launch the Streamlit app:

```bash
streamlit run app.py
```

The app will open in your default browser. You can use the sidebar to navigate between:
- **Upload Image:** Upload a handwritten character image for prediction.
- **Draw on Canvas:** Draw a character directly on the screen and get instant predictions.
- **View History:** See the history of all past predictions.

## Sample Outputs
- The model outputs a predicted character and a confidence score percentage.
- The `results/` directory will contain training accuracy/loss graphs and a detailed confusion matrix.

## Dependencies
- `tensorflow`
- `opencv-python`
- `numpy`
- `matplotlib`
- `streamlit`
- `streamlit-drawable-canvas`
- `scikit-learn`
- `pandas`
- `emnist`
- `Pillow`
- `seaborn`
