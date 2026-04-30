🐶🐱 Dog vs Cat Image Classifier (CNN)

This is a beginner-level Convolutional Neural Network (CNN) project built using TensorFlow and Keras.
The model is trained to classify an input image as either a dog or a cat.

🚀 Overview

The project demonstrates a basic end-to-end machine learning workflow:

Image preprocessing
Training a CNN model
Making predictions on new images

This is an initial version created for learning and experimentation.

🛠 Tech Stack
Python
TensorFlow / Keras
NumPy
📂 Project Structure
data/
 ├── train/
 │    ├── cats/
 │    └── dogs/
 ├── test/
 │    └── 11.png

nuron.py
⚙️ How It Works
Images are loaded using ImageDataGenerator
All images are resized to 64x64
Pixel values are normalized (0–1)
A simple CNN model is trained:
Convolution layer
MaxPooling
Flatten
Dense layers
Model predicts whether an image is a dog or cat
▶️ How to Run
Install dependencies:
pip install tensorflow numpy
Run the script:
python nuron.py
Output:
It's a dog!

or

It's a cat!
⚠️ Notes
This model is trained on a very small dataset (~30 images)
Accuracy is limited and not suitable for production use
Built for learning purposes only
🔮 Future Improvements
Increase dataset size
Add validation dataset
Save and reuse trained model
Add simple UI for image upload
Improve model architecture
👨‍💻 Author

Bhuvnesh Raghav
Full Stack & Android Developer | Automation Systems
