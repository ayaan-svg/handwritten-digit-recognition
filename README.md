# Handwritten Digit Recognition (MNIST ANN)

A Python and TensorFlow/Keras project that trains an Artificial Neural Network (ANN) on the MNIST dataset to recognize handwritten digits (`0–9`), generates detailed evaluation reports, and supports real-time predictions on custom user-supplied handwriting images.

---

## Project Structure

```text
AI PROJECT/
├── Digit_recogbition.py       # Main pipeline: data loading, ANN training, evaluation, & real-time prediction
├── extract_mnist.py           # Optional utility to unpack IDX binary files into PNG images (folders 0-9)
├── Requirements.txt           # Core Python dependencies
├── README.md                  # Project documentation
├── train-images.idx3-ubyte    # Raw MNIST training images (60,000 samples, 28x28 grayscale)
├── train-labels.idx1-ubyte    # Raw MNIST training labels (60,000 labels)
└── results/                   # Auto-generated outputs (created on first run)
    ├── digit_ann.keras            # Saved trained Keras model
    ├── metrics.txt                # Summary report, per-digit accuracy, & top confused pairs
    ├── confusion_matrix.csv       # Raw 10x10 confusion matrix counts
    ├── confusion_matrix.png       # Visual heatmap of test set predictions
    ├── training_curves.png        # Training vs. validation accuracy and loss curves
    ├── correct_examples.png       # Sample of correctly classified test digits
    ├── misclassified_examples.png # Highest-confidence misclassified test digits
    └── last_prediction.png        # Side-by-side preview of custom user input vs. 28x28 AI view
```

---

## Prerequisites & Installation

> **Note:** TensorFlow requires **Python 3.9 – 3.12**. If you have Python 3.13+ installed globally, explicitly create your virtual environment using Python 3.12.

1. **Create and activate a virtual environment** inside the project directory:
   ```powershell
   py -3.12 -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
   *(On macOS/Linux, use `python3.12 -m venv venv && source venv/bin/activate`.)*

2. **Install the required packages:**
   ```bash
   pip install -r Requirements.txt Pillow
   ```

---

## Usage

### 1. Train & Predict (Interactive Mode)
Run the main script:
```bash
python Digit_recogbition.py
```
* **First Run:** Automatically loads the local `.idx` files, carves out a stratified 10,000-image holdout test set (if `t10k-*` test files are not present), trains the ANN for 10 epochs, saves all evaluation charts and `digit_ann.keras` into `results/`, and launches the real-time prediction prompt.
* **Subsequent Runs:** Detects the existing `results/digit_ann.keras` model and lets you choose between:
  * **`[1]` Predict a custom digit image (real-time):** Drag and drop any image file (`.png`, `.jpg`, etc.) into the terminal or paste its path. After each prediction, you can test another image or quit.
  * **`[2]` Retrain the model from scratch:** Re-runs training and overwrites the saved model and evaluation reports.

### 2. Direct Command-Line Prediction
To classify a single image directly without interactive menus:
```bash
python Digit_recogbition.py path/to/your_digit.png
```

### 3. Extract Raw MNIST Images to PNGs (Optional)
If you want to visually browse the raw MNIST dataset in your file explorer:
```bash
python extract_mnist.py
```
This unpacks all 60,000 training images into `mnist_extracted/0/` through `mnist_extracted/9/`. *(Not required for training or prediction.)*

---

## How It Works

### Model Architecture (`digit_ANN`)
* **Input Layer:** Flattened 28×28 grayscale image (`784` features, normalized to `[0.0, 1.0]`).
* **Hidden Layer 1:** `128` units, ReLU activation.
* **Hidden Layer 2:** `64` units, ReLU activation.
* **Output Layer:** `10` units, Softmax activation (probability distribution over digits `0–9`).
* **Optimizer & Loss:** Adam optimizer with Sparse Categorical Cross-Entropy loss (`batch_size=128`, `epochs=10`, `validation_split=0.1`).

### Custom Image Preprocessing Pipeline
Because MNIST digits are white strokes centered on a pure black 28×28 background, `preprocess_custom_image()` automatically normalizes real-world photos or drawings before inference:
1. Converts the image to grayscale and checks border brightness to auto-invert light backgrounds (such as paper or MS Paint canvases).
2. Applies contrast stretching and thresholding to remove background shadows and paper grain.
3. Crops tightly around the detected ink strokes and resizes the longest side to `20` pixels while preserving aspect ratio.
4. Centers the digit by its center-of-mass inside a `28×28` black canvas and saves a visual comparison to `results/last_prediction.png`.

---

## Tips for Best Real-Time Prediction Results
* Write or draw **one bold, thick digit** per image.
* Use high contrast (e.g., dark marker on plain white paper, or a thick brush in MS Paint).
* Crop out notebook lines, heavy shadows, or extra text around the digit.
* Inspect `results/last_prediction.png` after a guess to verify how cleanly your digit was isolated and centered at 28×28 pixels.