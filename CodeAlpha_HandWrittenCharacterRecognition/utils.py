import os
import io
import zipfile
import numpy as np
import pandas as pd
import scipy.io as sio
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import cv2

# Path to the zip file we downloaded manually
EMNIST_ZIP_PATH = os.path.join(os.path.expanduser('~'), '.keras', 'datasets', 'emnist-matlab.zip')
EMNIST_MAT_NAME = 'matlab/emnist-letters.mat'


def _load_emnist_letters_from_zip():
    """
    Loads EMNIST Letters dataset directly from the downloaded matlab zip file
    using scipy.io - no third-party EMNIST libraries needed.
    Returns: (x_train, y_train), (x_test, y_test)
    """
    if not os.path.exists(EMNIST_ZIP_PATH):
        raise FileNotFoundError(
            f"EMNIST zip not found at: {EMNIST_ZIP_PATH}\n"
            "Please download it manually from:\n"
            "  https://biometrics.nist.gov/cs_links/EMNIST/matlab.zip\n"
            f"and save it to: {EMNIST_ZIP_PATH}"
        )

    print(f"Reading EMNIST from: {EMNIST_ZIP_PATH}")
    with zipfile.ZipFile(EMNIST_ZIP_PATH, 'r') as z:
        with z.open(EMNIST_MAT_NAME) as f:
            mat_bytes = io.BytesIO(f.read())

    mat = sio.loadmat(mat_bytes)
    dataset = mat['dataset']

    # Extract train data
    x_train = dataset['train'][0, 0]['images'][0, 0]   # shape: (N, 784)
    y_train = dataset['train'][0, 0]['labels'][0, 0]   # shape: (N, 1)

    # Extract test data
    x_test  = dataset['test'][0, 0]['images'][0, 0]
    y_test  = dataset['test'][0, 0]['labels'][0, 0]

    # Reshape to 28x28 images
    x_train = x_train.reshape(-1, 28, 28).astype('uint8')
    x_test  = x_test.reshape(-1, 28, 28).astype('uint8')

    # EMNIST is stored transposed — fix orientation to match MNIST
    x_train = np.transpose(x_train, (0, 2, 1))
    x_test  = np.transpose(x_test,  (0, 2, 1))

    # Labels: 1-26 (A-Z)
    y_train = y_train.flatten().astype('int32')
    y_test  = y_test.flatten().astype('int32')

    return (x_train, y_train), (x_test, y_test)


def load_and_preprocess_data():
    """
    Loads MNIST and EMNIST Letters datasets, merges them,
    normalizes, and splits them for CNN input.
    """
    print("Loading MNIST Dataset...")
    (x_mnist_train, y_mnist_train), (x_mnist_test, y_mnist_test) = mnist.load_data()

    print("Loading EMNIST Letters Dataset...")
    (x_letters_train, y_letters_train), (x_letters_test, y_letters_test) = _load_emnist_letters_from_zip()

    # EMNIST Labels: 1-26 (A-Z) → shift to 10-35 to follow digits 0-9
    y_letters_train = y_letters_train + 9   # 1->10, 2->11, ... 26->35
    y_letters_test  = y_letters_test + 9

    print("Merging Datasets...")
    x_train = np.concatenate((x_mnist_train, x_letters_train), axis=0)
    y_train = np.concatenate((y_mnist_train, y_letters_train), axis=0)

    x_test  = np.concatenate((x_mnist_test, x_letters_test), axis=0)
    y_test  = np.concatenate((y_mnist_test, y_letters_test), axis=0)

    print("Normalizing and Reshaping...")
    x_train = x_train.astype('float32') / 255.0
    x_test  = x_test.astype('float32') / 255.0

    # Add channel dimension (for CNN)
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test  = x_test.reshape(-1, 28, 28, 1)

    # One-hot encode: 36 classes (10 digits + 26 letters)
    num_classes = 36
    y_train = to_categorical(y_train, num_classes)
    y_test  = to_categorical(y_test,  num_classes)

    # Validation split
    x_train, x_val, y_train, y_val = train_test_split(
        x_train, y_train, test_size=0.1, random_state=42
    )

    print(f"Training data shape:   {x_train.shape}")
    print(f"Validation data shape: {x_val.shape}")
    print(f"Test data shape:       {x_test.shape}")

    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def preprocess_image(image):
    """
    Preprocess a single image for prediction.
    Expects a NumPy array (image).
    """
    if len(image.shape) == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif len(image.shape) == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        gray = image

    resized    = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
    normalized = resized.astype('float32') / 255.0
    reshaped   = normalized.reshape(1, 28, 28, 1)
    return reshaped


def get_class_mapping():
    """
    Returns a dictionary mapping class indices to characters.
    0-9  -> '0'-'9'
    10-35 -> 'A'-'Z'
    """
    mapping = {}
    for i in range(10):
        mapping[i] = str(i)
    for i in range(10, 36):
        mapping[i] = chr(i - 10 + ord('A'))
    return mapping


def save_prediction_history(image_name, predicted_char, confidence):
    """
    Saves the prediction to a CSV file.
    """
    history_file = 'results/history.csv'
    os.makedirs('results', exist_ok=True)

    data = {
        'Image':               [image_name],
        'Predicted Character': [predicted_char],
        'Confidence (%)':      [f"{confidence * 100:.2f}"]
    }
    df_new = pd.DataFrame(data)

    if os.path.exists(history_file):
        df = pd.read_csv(history_file)
        df = pd.concat([df, df_new], ignore_index=True)
    else:
        df = df_new

    df.to_csv(history_file, index=False)


def load_prediction_history():
    """
    Loads the prediction history.
    """
    history_file = 'results/history.csv'
    if os.path.exists(history_file):
        return pd.read_csv(history_file)
    return pd.DataFrame(columns=['Image', 'Predicted Character', 'Confidence (%)'])
