\# Brain MRI Image Category Classification



\## Project Overview

This project implements deep learning models to classify brain MRI images into two categories:

\- Glioma

\- No Tumor



It compares five deep learning architectures and provides a simple Streamlit interface for image prediction.



\## Dataset

\[Brain Tumor MRI Dataset - Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)



\- Training: 16 images (8 per class)

\- Testing: 4 images (2 per class)



The original dataset is not included in this repository.



\## Models Implemented

1\. Multi-Layer Perceptron (MLP)

2\. Convolutional Neural Network (CNN)

3\. ResNet18 Transfer Learning

4\. CNN-LSTM Hybrid Model

5\. Vision Transformer (ViT)



\## Technologies Used

\- Python

\- PyTorch

\- Torchvision

\- Scikit-learn

\- Matplotlib

\- Streamlit



\## Run the Application



Install dependencies:



```bash

pip install -r requirements.txt

```



Launch the application:



```bash

python -m streamlit run app.py

```



## Important Note

This is an educational implementation using a very small selected dataset. Evaluation results are preliminary and should not be interpreted as evidence of clinical performance.



This application is not intended for medical diagnosis.


