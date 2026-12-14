# Emotion Recognition

This webcam classifier puts a label above each face it detects. I wanted the label to follow a change in expression without jumping around every time the camera caught a blurry frame.

![Illustrated webcam example showing the face box and the predicted label happy](readme-assets/webcam.webp)

## Try the trained model

The repository includes [the model](emotion_model.h5) and [its seven labels](labels.json). You only need a webcam and a Python environment with TensorFlow and OpenCV to try it.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python detect_emotion.py
```

On Windows, activate with `.venv\Scripts\activate.bat` in Command Prompt. Allow camera access, then press **q** in the video window to quit.

## Why average eight predictions?

A single frame can be blurry, or the face box can shift a few pixels. Either can change the top prediction even when the expression looks the same.

[The detector](detect_emotion.py) matches each face to a nearby detection from a previous frame. It keeps up to eight sets of class probabilities per face, averages each class's scores and displays the highest-scoring label. A longer history steadies the label but slows its response to a new expression.

The labels describe visible expressions. A webcam can't tell you how someone feels.

## Train your own model

[The training script](train_model.py) expects the [FER2013 dataset](https://www.kaggle.com/datasets/msambare/fer2013) in the repository root. Put images in `fer2013/train/` and `fer2013/test/`. Under each, create a folder for each label.

`angry` · `disgust` · `fear` · `happy` · `neutral` · `sad` · `surprise`

Back up `emotion_model.h5` and `labels.json` if you want to keep the bundled pair. Training writes to those same filenames.

```sh
python -m pip install pillow scipy
python train_model.py
```

Training uses 64 × 64 grayscale crops, class weights and image augmentation. The script uses `test/` for validation and saves the checkpoint with the highest validation accuracy.
