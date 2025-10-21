import numpy as np
import cv2
from tensorflow import keras

model=keras.models.load_model("dogs_vs_cats_model.h5")

img_path="luna.jpg"
img=cv2.imread(img_path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # convert BGR -> RGB (OpenCV citește invers)

img_resized=cv2.resize(img, (150,150))


img_array = img_resized.astype("float32") / 255.0


img_array = np.expand_dims(img_array, axis=0)

pred = model.predict(img_array)[0][0]


if pred > 0.5:
    print(f"Câine - (probabilitate: {pred:.4f})")
else:
    print(f"Pisică - (probabilitate: {1 - pred:.4f})")