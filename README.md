<h1 align="center"><img src="readme-assets/title.svg" alt="Emotion Recognition" width="100%"></h1>

<p align="center">
  <a href="detect_emotion.py">Detector</a> &nbsp;·&nbsp;
  <a href="#model">Model</a> &nbsp;·&nbsp;
  <a href="#setup">Setup</a> &nbsp;·&nbsp;
  <a href="#training">Training</a>
</p>

**Emotion Recognition** is a Python project for training and running a facial expression classifier. It includes a convolutional neural network trained on FER2013, a saved checkpoint and a webcam application that labels multiple faces in real time.

The predictions describe visible expressions. They cannot establish how someone feels.

## Model

| Component | Implementation |
| --- | --- |
| Input | 64 × 64 grayscale face crops, with pixel values scaled to the range 0–1 during training |
| Classifier | TensorFlow and Keras CNN with five convolutional layers, three pooling stages and a seven-class softmax output |
| Face detection | OpenCV's frontal-face Haar cascade |
| Tracking | Nearest face centre within 80 pixels, with inactive tracks removed after 1.5 seconds |
| Display | The label with the highest average probability across the last eight predictions for each face |

The [label map](labels.json) uses `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad` and `surprise`.

<details>
<summary><strong>Illustrated output</strong> · Webcam overlay and tracking limits</summary>

![Illustration of a webcam frame with a face rectangle and the predicted expression happy](readme-assets/webcam.webp)

[The detector](detect_emotion.py) averages probabilities separately for each track. This reduces flicker but can delay a label change. Matching by position can mix up tracks when faces cross.

</details>

## Setup

Use a Python version supported by TensorFlow, a desktop session and a webcam. The bundled [model](emotion_model.h5) and [class labels](labels.json) are sufficient for inference.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python detect_emotion.py
```

On Windows, activate with `.venv\Scripts\activate.bat` in Command Prompt. The detector opens camera index `0`. Allow camera access and press <kbd>q</kbd> in the video window to quit.

**Manual check.** A detected face should have a box and one of the seven labels. Moving out of frame should remove the overlay.

## Training

Download [FER2013](https://www.kaggle.com/datasets/msambare/fer2013) and place `fer2013/train/` and `fer2013/test/` next to [`train_model.py`](train_model.py). Both splits need one subdirectory per label, such as `fer2013/train/happy/`.

**Back up `emotion_model.h5` and `labels.json` before retraining.** The script writes to both filenames.

```sh
python -m pip install pillow scipy
python train_model.py
```

Training uses batches of 64 for up to 40 epochs, with image augmentation, class weighting and early stopping. The checkpoint tracks the best validation accuracy. Since the script uses `test/` for validation, a separate holdout is needed for an independent accuracy estimate.

[MIT license](LICENSE)
