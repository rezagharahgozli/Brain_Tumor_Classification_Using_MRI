# MRI Brain Tumor Classifier

This project is a deep learning web application for brain MRI image classification.  
Users can upload an MRI image, and the model predicts the tumor type or confirms that no tumor is present.

The application is built with **Streamlit** and uses a trained model loaded with **joblib**.

![App Screenshot](images/Screenshot.png)

## Objective

The goal of this project is to develop an end-to-end machine learning application for brain tumor classification using MRI images.

This project was inspired by real-world challenges in MRI imaging, where variations in the magnetic field (B0) and physiological motion (such as breathing) can affect image quality.

By building this system, I aim to demonstrate my ability to work with medical imaging data, perform image preprocessing, and apply deep learning models to extract meaningful information from MRI scans.

This project reflects my interest in medical imaging, MRI data analysis, and the integration of AI techniques to improve diagnostic processes and imaging accuracy.

## Features

- Upload MRI brain images in `.jpg`, `.jpeg`, or `.png` format
- Automatic image preprocessing
- Multi-class prediction for brain tumor types
- Confidence score display
- Tumor / No tumor result summary
- Probability scores for all classes

## Classes

The model predicts one of the following classes:

- glioma
- meningioma
- notumor
- pituitary

If the predicted class is `notumor`, the app shows **No tumor detected**.  
Otherwise, it shows **Tumor detected**.

## Technologies Used

- Python
- Streamlit
- TensorFlow / Keras
- NumPy
- Pillow
- Joblib
## Dataset

The dataset used in this project is not included in the repository due to its size.

You can download it from the following link:
https://www.kaggle.com/datasets/mohmmadreza/brain-tumor-classification-using-mri
## Project Structure

```bash
project/
│
├── app.py
├── models/
│   └── model.pkl
├── requirements.txt
└── README.md
```
## How It Works
The user uploads an MRI image.
The image is converted to RGB.
The image is resized to 128 x 128.
Pixel values are normalized by dividing by 255.0.
The processed image is passed to the trained model.
The predicted class and confidence score are displayed.




## Install dependencies:

pip install -r requirements.txt
Requirements

## Example requirements.txt:

streamlit
tensorflow
numpy
pillow
joblib
Run the App
streamlit run app.py
Example Output
Predicted class: glioma
Confidence: 96.42%
Result: Tumor detected

or

Predicted class: notumor
Confidence: 98.11%
Result: No tumor detected
## Notes
The model expects RGB MRI images resized to 128x128
The class order must match the order used during training
For best results, use clear MRI scan images similar to the training data


## Future Improvements
Add drag-and-drop upload UI
Show MRI preview with better styling
Add Grad-CAM or heatmap visualization
Improve model accuracy with more training data
Deploy the app online using Streamlit Cloud or Render
## Author

Mohammadreza Gharahgozlee
Python Developer | Data & AI Enthusiast
git hub