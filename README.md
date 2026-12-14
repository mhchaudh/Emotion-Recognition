# Emotion Recognition

A webcam-based facial expression classifier built with OpenCV and TensorFlow.

<img src="https://raw.githubusercontent.com/mhchaudh/Portfolio-2/main/public/emotion.png" alt="Facial expression recognition project preview" width="100%">

## Model

A convolutional neural network trained on FER2013 predicts seven expression labels: angry, disgust, fear, happy, neutral, sad and surprise.

The detector uses a Haar cascade to locate faces, normalizes each face crop and averages the most recent eight probability vectors per tracked face to reduce flicker.

- 64 × 64 grayscale training images
- Three convolutional blocks with 64, 128 and 256 filters
- Batch normalization, dropout, augmentation and class weighting

## Run

The repository includes the trained model and class labels. A webcam is required.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python detect_emotion.py
```

On Windows use `venv\Scripts\activate`. Press `q` to exit the webcam window.

## Train your own model

Download the FER2013 dataset from Kaggle and place the class folders in `fer2013/train/` and `fer2013/test/`.

```bash
python train_model.py
```

Training writes the model weights and label map to the repository directory. Training time depends on hardware.

[Training script](train_model.py) · [Detector](detect_emotion.py) · [License](LICENSE)

Predictions describe visible expressions, not a person's internal emotional state.
