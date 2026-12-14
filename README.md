# Emotion Recognition System

Emotion Recognition System is a computer vision project for detecting human faces and classifying emotions in real time. It uses deep learning to recognize expressions such as happiness, sadness, anger, surprise, and neutral from images or a live webcam feed.

## Tech Stack

* Python
* TensorFlow
* Keras
* OpenCV
* NumPy
* Matplotlib
* FER2013

## Run Locally

Download the FER2013 dataset from Kaggle and place it in the project directory with the following structure:

```text
fer2013/
├── train/
│   ├── happy/
│   ├── sad/
│   ├── angry/
│   └── ...
└── test/
    ├── happy/
    ├── sad/
    ├── angry/
    └── ...
```


Create a virtual environment and install the dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the virtual environment with:

```bash
venv\Scripts\activate
```

Train the emotion recognition model:

```bash
python train_model.py
```

Training may take a couple of hours depending on your hardware and training configuration. Using a compatible GPU can significantly reduce the training time.

Once training is complete, run the real-time emotion detector:

```bash
python detect_emotion.py
```

A webcam window will open and display the detected faces and predicted emotions in real time. Press `q` to close the program.
