# Emotion Recognition

Real-time facial expression classification from a webcam using OpenCV and a convolutional neural network.

`Python` `TensorFlow` `Keras` `OpenCV` `FER2013`

## Inference pipeline

```text
Webcam frame
  -> Grayscale + Haar cascade face detection
  -> Resize and normalize face crop
  -> CNN probability distribution
  -> Average recent predictions per tracked face
  -> Display predicted expression
```

The model classifies seven expression categories: angry, disgust, fear, happy, neutral, sad and surprise. The detector averages up to eight recent predictions to reduce label flicker.

## Model

| Component | Configuration |
| --- | --- |
| Training input | 64 × 64 grayscale images |
| Convolution blocks | 64, 128 and 256 filters |
| Regularization | Batch normalization, dropout, augmentation, label smoothing |
| Training | Adam, class weighting, early stopping, learning-rate reduction |

## Run the detector

The repository includes model weights and a label map, so retraining is optional.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python detect_emotion.py
```

On Windows, activate with `venv\Scripts\activate`. A working webcam is required; press `q` to exit.

## Train from scratch

Download FER2013 from Kaggle and arrange the dataset as follows, with one subdirectory per expression class:

```text
fer2013/
  train/
    angry/
    happy/
    ...
  test/
    angry/
    happy/
    ...
```

```bash
python train_model.py
```

Training time depends on hardware. The script writes model weights and class labels to the project directory.

[Training code](train_model.py) · [Inference code](detect_emotion.py) · [License](LICENSE)

The predictions describe visible expression categories, not a person's actual emotional state.
