import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from utils import load_and_preprocess_data, get_class_mapping

def create_model(input_shape=(28, 28, 1), num_classes=36):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        Flatten(),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam', 
                  loss='categorical_crossentropy', 
                  metrics=['accuracy'])
    return model

def plot_training_history(history, save_dir='results'):
    os.makedirs(save_dir, exist_ok=True)
    
    # Accuracy Plot
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.savefig(os.path.join(save_dir, 'accuracy_plot.png'))
    plt.close()
    
    # Loss Plot
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(os.path.join(save_dir, 'loss_plot.png'))
    plt.close()

def evaluate_model(model, x_test, y_test, save_dir='results'):
    os.makedirs(save_dir, exist_ok=True)
    
    print("Evaluating Model...")
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test Accuracy: {accuracy*100:.2f}%")
    print(f"Test Loss: {loss:.4f}")
    
    y_pred = model.predict(x_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)
    
    mapping = get_class_mapping()
    target_names = [mapping[i] for i in range(len(mapping))]
    
    # Classification Report
    print("\nClassification Report:")
    report = classification_report(y_true_classes, y_pred_classes, target_names=target_names)
    print(report)
    with open(os.path.join(save_dir, 'classification_report.txt'), 'w') as f:
        f.write(report)
    
    # Confusion Matrix
    cm = confusion_matrix(y_true_classes, y_pred_classes)
    plt.figure(figsize=(20, 16))
    sns.heatmap(cm, annot=False, cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'))
    plt.close()

def main():
    # 1. Load and preprocess data
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_and_preprocess_data()
    
    # 2. Create model
    model = create_model(num_classes=y_train.shape[1])
    model.summary()
    
    # 3. Data Augmentation
    datagen = ImageDataGenerator(
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1
    )
    datagen.fit(x_train)
    
    # 4. Callbacks
    os.makedirs('models', exist_ok=True)
    checkpoint = ModelCheckpoint('models/cnn_model.h5', 
                                 monitor='val_accuracy', 
                                 save_best_only=True, 
                                 verbose=1)
    early_stopping = EarlyStopping(monitor='val_loss', 
                                   patience=5, 
                                   restore_best_weights=True,
                                   verbose=1)
    
    # 5. Train Model
    epochs = 20 # Can be adjusted
    batch_size = 128
    
    print("Starting training...")
    history = model.fit(
        datagen.flow(x_train, y_train, batch_size=batch_size),
        validation_data=(x_val, y_val),
        epochs=epochs,
        steps_per_epoch=len(x_train) // batch_size,
        callbacks=[checkpoint, early_stopping]
    )
    
    # 6. Plot history
    plot_training_history(history)
    
    # 7. Evaluate
    evaluate_model(model, x_test, y_test)
    print("Training Complete. Model saved to models/cnn_model.h5")

if __name__ == '__main__':
    main()
