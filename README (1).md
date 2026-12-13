# AI-Powered Sign Language Recognition and Text Translation

## Project Overview

An assistive communication prototype that recognizes American Sign Language (ASL) alphabet gestures from a live webcam feed using a convolutional neural network (CNN). The application displays predicted letters and allows users to compose editable text and read it aloud using text-to-speech. The project explores accessible human–computer interaction through computer vision and deep learning.

## Key Features

- Live webcam-based gesture recognition using a defined region of interest (ROI).
- ASL alphabet classification with prediction confidence displayed on screen.
- Manual text composition by selecting recognized letters with confidence above 85%.
- Controls for adding spaces, deleting characters, clearing words and resetting sentences.
- Offline text-to-speech through `pyttsx3`, subject to available system voices.
- A pretrained Keras model and a separate training pipeline.

## Dataset

The training script uses the [ASL Alphabet dataset on Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet). The supplied download script (`jjj.py`) retrieves and extracts the dataset using the Kaggle API. The intended categories are A–Z plus `del`, `nothing` and `space` (29 classes). Training assigns class indices in alphabetical folder order. Consult the original dataset page for its license and usage conditions.

Images are converted to grayscale, resized to 64 × 64 pixels and normalized to [0, 1]. Labels are one-hot encoded. The training script uses an 80/20 random split with seed 42; the held-out portion is used for validation during training, not as an independent final test set.

## Model Architecture

The training pipeline defines the following CNN architecture for the 29-class ASL Alphabet dataset:

| Layer | Configuration |
| --- | --- |
| Input | 64 × 64 × 1 grayscale image |
| Conv2D | 32 filters, 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Conv2D | 64 filters, 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Flatten | Feature vector |
| Dense | 128 units, ReLU |
| Dropout | 0.5 |
| Output | 29 classes, Softmax |

### Training Configuration

| Parameter | Value |
| --- | --- |
| Optimizer | Adam |
| Loss | Categorical cross-entropy |
| Epochs | 10 |
| Batch size | 64 |
| Metric | Accuracy |
| Training/validation split | 80/20 |

## System Workflow

```mermaid
flowchart TD
    A[Webcam input] --> B[Extract hand ROI]
    B --> C[Grayscale and resize to 64 x 64]
    C --> D[Normalize pixel values]
    D --> E[CNN prediction]
    E --> F[Display class and confidence]
    F --> G[User adds recognized character]
    G --> H[Editable text]
    H --> I[Optional speech output]
```

## Technologies

Python, TensorFlow, Keras, OpenCV, NumPy, scikit-learn, Matplotlib, pyttsx3 and Kaggle API.

## Project Structure

```text
Sign-Language-Recognition-and-Translation/
├── README.md
├── requirements.txt
├── jjj.py                  # Dataset download
├── train_asl.py            # CNN training
├── ppp.py                  # Webcam application
├── model/
│   └── asl_model.h5        # Model used by the webcam application
├── asl_model_trained.h5    # Training output
└── dataset/                # Local dataset (download separately)
```

## Installation and Usage

Open the project folder in Visual Studio Code and open its terminal. A webcam and a desktop environment with OpenCV GUI support are required.

```bash
python -m pip install -r requirements.txt
python -m pip install pyttsx3 kaggle
```

### Run with the Pretrained Model

The webcam application loads its pretrained model from `model/asl_model.h5`. Keep the original application model in that location. The separately saved training output, `asl_model_trained.h5`, is not required to launch the application.

Launch the application:

```bash
python ppp.py
```

Position your hand inside the marked region, use **Add Letter** to append a recognized character, use the editing buttons to compose text, and select **Read** to hear the sentence. Press `q` to exit.

### Train the Model from Scratch (Optional)

Configure Kaggle API authentication according to Kaggle's instructions. Do not commit credentials to GitHub.

```bash
python jjj.py
```

Organize the extracted dataset so that `dataset/asl_alphabet_train/` directly contains the class directories. Then run:

```bash
python train_asl.py
```

The script saves `asl_model_trained.h5` as a separate training output and displays training and validation accuracy and loss curves. Training may require substantial memory because all images are loaded into arrays.

## Evaluation and Results

The training script tracks accuracy and loss on the training and validation splits. Training and validation curves are displayed after training. Independent test performance is not reported here.

## Limitations and Future Work

- The prototype recognizes isolated ASL alphabet gestures rather than translating continuous signed language or its grammar.
- Text composition requires manual confirmation; the confidence threshold is not a measured accuracy score.
- Lighting, hand position, background and signer variability may affect predictions.
- Future improvements include robust hand tracking, signer-independent testing, sequence modeling for dynamic gestures, and evaluation with intended users.

## Acknowledgments

ASL Alphabet dataset by grassknoted on Kaggle. This repository documents an educational AI and assistive communication prototype.
