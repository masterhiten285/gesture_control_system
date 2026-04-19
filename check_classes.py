from tensorflow.keras.preprocessing.image import ImageDataGenerator

# -------- PATH --------
train_dir = r"D:\projects\hand tracking\dataset\train"

# -------- GENERATOR --------
datagen = ImageDataGenerator(rescale=1./255)

data = datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),   # IMPORTANT (must match training)
    batch_size=32,
    class_mode='categorical',
    shuffle=False             # IMPORTANT (for consistent mapping)
)

# -------- PRINT CLASS INDEX --------
print("Class Indices:")
print(data.class_indices)