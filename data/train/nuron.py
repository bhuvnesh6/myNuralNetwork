import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
import numpy as np

# 1. Image Data PreProcessing
train_datagen = ImageDataGenerator(rescale=1./255)

# loading data
train_generator = train_datagen.flow_from_directory(
    'data/train',
    target_size=(64, 64),
    batch_size=4,
    class_mode='binary'
)

# 2. Building the CNN model
model = Sequential([
    Input(shape=(64, 64, 3)),
    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Flatten(),
    Dense(units=128, activation='relu'),
    Dense(units=1, activation='sigmoid')  # Binary output
])

# compiling model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# training model
model.fit(train_generator, epochs=10)

# 3. Testing the model
test_image_path = 'data/test/11.png'
test_img = load_img(test_image_path, target_size=(64, 64))
test_img = img_to_array(test_img)
test_img = np.expand_dims(test_img, axis=0)
test_img_normalized = test_img / 255.0  # Normalize

result = model.predict(test_img_normalized)

if result[0][0] > 0.5:
    print('It\'s a dog!')
else:
    print('It\'s a cat!')
