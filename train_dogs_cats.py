
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping

# --------- setări ----------
IMG_SIZE = (150, 150)
BATCH = 32



datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,  
    rotation_range=15,
    width_shift_range=0.05,
    height_shift_range=0.05,
    shear_range=0.05,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode="nearest",
)

train_gen = datagen.flow_from_directory(
    "training_set",           # trebuie să conțină DOAR subfolderele: cats/ și dogs/
    target_size=IMG_SIZE,
    batch_size=BATCH,
    class_mode="binary",      # 2 clase => sigmoid
    subset="training",
)

val_gen = datagen.flow_from_directory(
    "training_set",
    target_size=IMG_SIZE,
    batch_size=BATCH,
    class_mode="binary",
    subset="validation",
)

print("Class indices:", train_gen.class_indices)  # {'cats': 0, 'dogs': 1}

model = models.Sequential([
    layers.Conv2D(32, (3,3), activation="relu", input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation="relu"),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(128, (3,3), activation="relu"),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(1, activation="sigmoid"),   # clasificare binară
])

early_stop=EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=50,
    callbacks=[early_stop],
)

model.save("dogs_vs_cats_model.h5")
print("Model salvat -> dogs_vs_cats_model.h5")
