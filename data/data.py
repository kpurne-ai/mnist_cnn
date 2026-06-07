import csv
import os

import torch
from torch.utils.data import DataLoader, TensorDataset


def load_fashion_mnist_csv(filename):
    path = os.path.join(os.path.dirname(__file__), filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV data file not found: {path}")

    labels = []
    images = []

    with open(path, newline="") as csvfile:
        reader = csv.reader(csvfile)
        next(reader, None)
        for row in reader:
            if not row:
                continue
            labels.append(int(row[0]))
            pixels = [float(value) / 255.0 for value in row[1:]]
            images.append(pixels)

    images_tensor = torch.tensor(images, dtype=torch.float32).reshape(-1, 1, 28, 28)
    labels_tensor = torch.tensor(labels, dtype=torch.long)

    return TensorDataset(images_tensor, labels_tensor)


train_dataset = load_fashion_mnist_csv("fashion-mnist_train.csv")
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)


test_dataset = load_fashion_mnist_csv("fashion-mnist_test.csv")
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

