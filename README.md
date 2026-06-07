# MNIST CNN - Fashion MNIST Classifier

A PyTorch-based Convolutional Neural Network (CNN) for classifying Fashion MNIST dataset. This project demonstrates a complete machine learning pipeline including data loading, model training, and evaluation.

## 📋 Project Overview

This repository contains a CNN implementation trained on the Fashion MNIST dataset to classify 10 different clothing categories:
- T-shirt/top
- Trouser
- Pullover
- Dress
- Coat
- Sandal
- Shirt
- Sneaker
- Bag
- Ankle boot

## 🏗️ Project Structure

```
mnist_cnn/
├── README.md                      # Project documentation
├── train.py                       # Training script
├── evaluate.py                    # Evaluation script
├── model.pth                      # Trained model weights
├── data/
│   ├── __init__.py
│   ├── data.py                   # Data loading utilities
│   ├── fashion-mnist_train.csv   # Training dataset
│   └── fashion-mnist_test.csv    # Test dataset
├── models/
│   ├── __init__.py
│   └── cnn.py                    # CNN model architecture
└── .gitignore                    # Git ignore configuration
```

## 🤖 Model Architecture

The CNN consists of:
- **Feature Extraction (Convolutional Layers):**
  - Conv2d(1 → 16 channels, 3×3 kernel)
  - ReLU activation
  - MaxPool2d(2×2)
  - Conv2d(16 → 32 channels, 3×3 kernel)
  - ReLU activation
  - MaxPool2d(2×2)

- **Classification (Fully Connected Layers):**
  - Flatten layer
  - Linear(32×7×7 → 128)
  - ReLU activation
  - Linear(128 → 10 classes)

## 📊 Dataset

- **Training samples:** 60,000 images
- **Test samples:** 10,000 images
- **Image size:** 28×28 pixels (grayscale)
- **Format:** CSV files with pixel values (0-255) normalized to (0-1)

## 🛠️ Installation

### Prerequisites
- Python 3.7+
- PyTorch
- NumPy

### Setup

1. Clone the repository:
```bash
git clone https://github.com/kpurne-ai/mnist_cnn.git
cd mnist_cnn
```

2. Create a virtual environment (optional but recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install torch
```

## 🚀 Usage

### Training

To train the model on the Fashion MNIST dataset:

```bash
python train.py
```

**Training Configuration:**
- Optimizer: Adam (learning rate: 0.001)
- Loss function: Cross Entropy Loss
- Epochs: 10
- Batch size: 64
- Device: CPU (or GPU if available)

This will:
- Load the training dataset from `data/fashion-mnist_train.csv`
- Train the CNN for 10 epochs
- Save the trained model weights to `model.pth`
- Print loss for each epoch

### Evaluation

To evaluate the trained model on the test set:

```bash
python evaluate.py
```

This will:
- Load the trained model from `model.pth`
- Evaluate on the test dataset
- Print the test accuracy

## 📈 Expected Results

- **Training Loss:** Decreases over epochs (starting from ~2.3, converging to <0.3)
- **Test Accuracy:** Typically achieves 85-90% accuracy on the Fashion MNIST test set

## 🔧 Configuration

### Modifying Training Parameters

Edit `train.py` to modify:
- `num_epochs`: Number of training epochs
- Learning rate: `optim.Adam(model.parameters(), lr=0.001)`
- Batch size: `DataLoader(..., batch_size=64, ...)`

### Modifying Model Architecture

Edit `models/cnn.py` to:
- Add more convolutional layers
- Adjust kernel sizes and number of filters
- Modify fully connected layer dimensions

## 📝 File Descriptions

| File | Description |
|------|-------------|
| `train.py` | Main training loop with model saving |
| `evaluate.py` | Model evaluation on test dataset |
| `models/cnn.py` | CNN model class definition |
| `data/data.py` | Data loading and preprocessing utilities |

## 💾 Data Loading

The `data/data.py` module handles:
- Reading CSV files from the data folder
- Normalizing pixel values (0-255 → 0-1)
- Reshaping 1D pixel arrays to 28×28 images
- Creating PyTorch DataLoaders with specified batch sizes

## 🎯 Future Improvements

- Add data augmentation techniques
- Implement learning rate scheduling
- Add validation set monitoring
- Experiment with different architectures (ResNet, EfficientNet)
- Add TensorBoard logging for training visualization
- Implement early stopping

## 📄 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Contributions are welcome! Feel free to submit issues or pull requests to improve the project.

## 📧 Contact

For questions or feedback, please open an issue on the GitHub repository.

---

**Repository:** [github.com/kpurne-ai/mnist_cnn](https://github.com/kpurne-ai/mnist_cnn)
