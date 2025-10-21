# 🐾 Dogs vs Cats Image Classification

A convolutional neural network (CNN) built with **TensorFlow/Keras** to classify images of dogs and cats.  
The project demonstrates how to preprocess image data, train a deep learning model, and evaluate its performance.

---

## 📸 Project Overview

This project trains a convolutional neural network (CNN) to distinguish between **dogs** and **cats** using supervised learning.  
It uses a dataset of labeled images and performs automatic image preprocessing (rescaling, resizing, and augmentation).

---

## 🧱 Tech Stack

- **Python 3.10+**  
- **TensorFlow / Keras** – for building and training the CNN  
- **scikit-learn** – for splitting data and evaluation metrics  
- **OpenCV** – for optional image preprocessing and visualization  
- **Matplotlib** – for plotting accuracy and loss curves  

---

## 📂 Dataset

The dataset used is from Kaggle:  
👉 [Dogs vs Cats Dataset (tongpython/cat-and-dog)](https://www.kaggle.com/datasets/tongpython/cat-and-dog)

### Folder structure:
dogs_vs_cats/
│
├── training_set/
│ ├── cats/
│ └── dogs/
│
├── test_set/
│ ├── cats/
│ └── dogs/
│
|── train_dogs_cats.py
│
└── organize_dataset.py
│
└── specific.py
│
└── specific_image.jpg



Each subfolder contains `.jpg` images of cats and dogs for supervised training.

---

## ⚙️ Model Architecture

The CNN model uses multiple convolutional and pooling layers to extract image features, followed by dense layers for classification.

```python
model = keras.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3)),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

Compilation

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

🚀 Training

The training uses Keras’ ImageDataGenerator to automatically preprocess and augment the data:
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_gen = datagen.flow_from_directory(
    "training_set",
    target_size=(150,150),
    batch_size=32,
    class_mode="binary",
    subset="training"
)

val_gen = datagen.flow_from_directory(
    "training_set",
    target_size=(150,150),
    batch_size=32,
    class_mode="binary",
    subset="validation"
)

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=30
)

Example Output
Epoch 30/30
201/201 [==============================] - 60s 298ms/step
accuracy: 0.89 - val_accuracy: 0.87

🧪 Evaluation

You can evaluate the model using:
test_loss, test_acc = model.evaluate(val_gen)
print(f"Validation Accuracy: {test_acc:.2f}")
Typical accuracy achieved: ~88–90% after 30 epochs.

🐕 Testing on New Images
from tensorflow.keras.preprocessing import image
import numpy as np

img = image.load_img("dog.jpg", target_size=(150,150))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) / 255.0

prediction = model.predict(img_array)[0][0]
if prediction > 0.5:
    print("Prediction: 🐶 Dog")
else:
    print("Prediction: 🐱 Cat")

📈 Results
Metric	Value
Training Accuracy	~0.89
Validation Accuracy	~0.87
Loss	↓ steadily after ~10 epochs

Accuracy ↑ over epochs
Loss ↓ over epochs

💾 Model Saving
model.save("dogs_vs_cats_model.keras")
This saves the model for later use or deployment.