<h1 align="center"><img src="readme-assets/title.svg" alt="Emotion Recognition" width="100%"></h1>

<p align="center">
  <a href="detect_emotion.py">Detector</a> &nbsp;·&nbsp;
  <a href="#model">Model</a> &nbsp;·&nbsp;
  <a href="#setup">Setup</a> &nbsp;·&nbsp;
  <a href="#training">Training</a>
</p>

<p align="center">
  <code>Python</code> <code>TensorFlow</code> <code>Keras</code> <code>OpenCV</code> <code>NumPy</code> <code>FER2013</code>
</p>

**Emotion Recognition** is a facial expression classifier I trained on FER2013. The webcam app detects faces with OpenCV and runs a convolutional neural network on each face. The repository includes the training script and a saved model.

> **Interpreting a label** &nbsp; The model classifies visible expressions. It cannot establish how someone feels.

## <img src="readme-assets/section-01.svg" width="42" alt="" align="absmiddle">Model

| Component | Implementation |
| --- | --- |
| **Input** | 64 × 64 grayscale face crops, with pixel values scaled to the range 0–1 during training |
| **Classifier** | TensorFlow and Keras CNN with five convolutional layers, three pooling stages and a seven-class softmax output |
| **Face detection** | OpenCV's frontal-face Haar cascade |
| **Tracking** | Nearest face centre within 80 pixels, with inactive tracks removed after 1.5 seconds |
| **Display** | The label with the highest average probability over up to eight recent predictions per face |

The [label map](labels.json) uses `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad` and `surprise`.

**Tracking limits**<br>
Averaging predictions reduces flicker but can delay a label change. The [detector](detect_emotion.py) matches faces by position, so two people can swap labels when they cross paths.

## <img src="readme-assets/section-02.svg" width="42" alt="" align="absmiddle">Setup

Use a Python version supported by TensorFlow, a desktop session and a webcam. The bundled [model](emotion_model.h5) and [class labels](labels.json) are sufficient for inference.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python detect_emotion.py
```

On Windows, activate with `.venv\Scripts\activate.bat` in Command Prompt. The detector opens camera index `0`. Allow camera access and press <kbd>q</kbd> in the video window to quit.

**Quick check**<br>
Each detected face should have a box and one of the seven labels. Moving out of frame should remove the overlay.

## <img src="readme-assets/section-03.svg" width="42" alt="" align="absmiddle">Training

Download [FER2013](https://www.kaggle.com/datasets/msambare/fer2013) and place `fer2013/train/` and `fer2013/test/` next to [`train_model.py`](train_model.py). Both splits need one subdirectory per label, such as `fer2013/train/happy/`.

**Back up `emotion_model.h5` and `labels.json` before retraining.** The script writes to both filenames.

```sh
python -m pip install pillow scipy
python train_model.py
```

### Training and evaluation

The script uses batches of 64 for up to 40 epochs, with image augmentation, class weighting and early stopping. The checkpoint tracks the best validation accuracy. Since the script uses `test/` for validation, a separate holdout is needed for an independent accuracy estimate.

[MIT license](LICENSE)
