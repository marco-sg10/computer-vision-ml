# Project - Computer-Vision-ml

This project consists of two parts: handwritten digit classification using the sklearn `digits` dataset, and image classification of real-world objects (cats and dogs) using a Convolutional Neural Network (CNN).

## Project Structure

```
PROYECTO DE INTRO CS/
├── pregunta 1.py              # Part 1: Handwritten digits
├── pregunta 2.py              # Part 2: Image classification (cats vs dogs)
├── DATASET_ENTRENAMIENTO/     # Training dataset (share this folder with the instructor)
│   ├── GATOS/                 # 100 cat images
│   └── PERROS/                # 100 dog images
├── DATASET_PREDICCION/        # 10 new images for classification (5 cats + 5 dogs)
└── venv/                      # Python virtual environment
```

## Requirements

- Python 3.x
- `scikit-learn`
- `numpy`
- `opencv-python`
- `tensorflow`

Install dependencies:

```bash
pip install scikit-learn numpy opencv-python tensorflow
```

## Part 1: Handwritten Digits (`pregunta 1.py`)

### What it does

1. Loads the `digits` dataset from scikit-learn (1797 images of handwritten digits 0-9, each 8x8 pixels).
2. Computes the average 8x8 matrix for each digit (0-9).
3. Displays all 10 average matrices with colored terminal output (0 = black, 16 = white, intermediate values = grays).
4. Allows the user to input a new digit either by:
   - Providing an image file (PNG/JPG) that gets resized to 8x8 and converted to values 0-16.
   - Typing the 64 pixel values directly (8 rows of 8 values, each between 0 and 16).
5. Finds the 3 closest digits in the dataset using Euclidean distance.
6. If 2 or more of the 3 nearest neighbors share the same target, concludes that the input corresponds to that number.
7. Also compares the input against the 10 average matrices and concludes with the closest one.

### How to run

```bash
python "pregunta 1.py"
```

### Usage

The program presents a menu:

- **Option 1**: Show all 10 average digit matrices with colors.
- **Option 2**: Show the average matrix for a specific digit (0-9).
- **Option 3**: Input a new digit and classify it.
  - Choose method `a` to load from an image file, or `b` to type 64 values.
  - The program will display the 3 nearest neighbors, the conclusion from neighbors, and the conclusion from averages.
- **Option 4**: Exit.

<img width="515" height="846" alt="Captura desde 2026-12-01 14-18-43" src="https://github.com/user-attachments/assets/9736c9cf-7c78-4c03-a4b1-4351ca8a9932" />


## Part 2: Image Classification (`pregunta 2.py`)

### What it does

1. Loads training images from `DATASET_ENTRENAMIENTO/GATOS/` and `DATASET_ENTRENAMIENTO/PERROS/` (100 images each).
2. Resizes all images to 150x150 pixels and normalizes pixel values to [0, 1].
3. Trains a CNN with the following architecture:
   - Conv2D(32, 3x3) + ReLU + MaxPooling2D
   - Conv2D(64, 3x3) + ReLU + MaxPooling2D
   - Flatten + Dense(64) + ReLU
   - Dense(2) + Softmax
4. Uses `sparse_categorical_crossentropy` loss, `adam` optimizer, 10 epochs, batch size 32, 20% validation split.
5. After training, classifies the 10 images in `DATASET_PREDICCION/` and prints the predicted class (GATOS or PERROS) with confidence percentage.

<img width="706" height="597" alt="image" src="https://github.com/user-attachments/assets/7d5a03d9-6cc2-4965-bdc8-8ae779e16f3d" />


### How to run

```bash
python "pregunta 2.py"
```

### Dataset sharing

Share the `DATASET_ENTRENAMIENTO` folder with `ibrossard@utec.edu.pe` so the instructor can see the training images organized by class (GATOS and PERROS subfolders).

### Optional: Live classification

If possible, bring a cat or dog to class so the instructor can take a new photo during the presentation. Place that photo in `DATASET_PREDICCION/` and re-run `pregunta 2.py` to classify it. Alternatively, have a collaborator send a photo from a remote location.

## Notes

- The training images were extracted from the Kaggle "Cats vs Dogs" dataset.
- All images are in `.jpg` format.
- The prediction folder contains 10 images: 5 cats (`gato_pred_XX.jpg`) and 5 dogs (`perro_pred_XX.jpg`).
