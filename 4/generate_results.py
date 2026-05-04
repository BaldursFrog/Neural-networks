import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import cv2
from keras.datasets import mnist
from sklearn.metrics import accuracy_score, confusion_matrix
from torch.utils.data import Dataset
from torch.utils.data import DataLoader, random_split


SEED = 42
ARTIFACT_DIR = "artifacts"
PHOTO_PATH = "photo.jpg"


class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        x = F.relu(self.fc1(x))
        x = F.softmax(self.fc2(x), dim=1)
        return x


class MnistDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = (self.images[index].astype("float32") / 255.0).reshape(1, 28, 28)
        label = int(self.labels[index])
        return torch.tensor(image.tolist(), dtype=torch.float32), torch.tensor(label, dtype=torch.long)


def train_epoch(model, data_loader, optimizer, loss_fn):
    model.train()
    for x, y in data_loader:
        optimizer.zero_grad()
        y_pred = model(x)
        loss = loss_fn(y_pred, y)
        loss.backward()
        optimizer.step()


def evaluate_model(model, data_loader, loss_fn):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for x, y in data_loader:
            y_pred = model(x)
            loss = loss_fn(y_pred, y)
            total_loss += loss.item()
    return total_loss / len(data_loader)


def predict(model, loader):
    model.eval()
    all_preds = []
    with torch.no_grad():
        for x, _ in loader:
            preds = model(x)
            _, pred_labels = torch.max(preds, 1)
            all_preds.extend(pred_labels.tolist())
    return all_preds


def save_loss_plot(losses):
    plt.figure(figsize=(7, 4.2))
    plt.plot(range(1, len(losses) + 1), losses, marker="o", color="#145c9e")
    plt.xlabel("Номер эпохи")
    plt.ylabel("Validation Loss")
    plt.grid(True, alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACT_DIR, "validation_loss.png"), dpi=180)
    plt.close()


def save_confusion_matrix_plot(cm):
    plt.figure(figsize=(6.5, 5.6))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.xlabel("Предсказанный класс")
    plt.ylabel("Истинный класс")
    plt.xticks(np.arange(10))
    plt.yticks(np.arange(10))
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > cm.max() * 0.55 else "black"
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACT_DIR, "confusion_matrix.png"), dpi=180)
    plt.close()


def save_predictions_plot(model, loader):
    images, labels = next(iter(loader))
    model.eval()
    with torch.no_grad():
        preds = model(images)
        _, pred_labels = torch.max(preds, 1)

    indexes = list(range(min(10, len(images))))
    fig, axes = plt.subplots(1, len(indexes), figsize=(12, 2.2))
    for idx, ax in zip(indexes, axes):
        ax.imshow(images[idx].squeeze().tolist(), cmap="gray")
        ax.set_title(f"{int(pred_labels[idx])}\nист.: {int(labels[idx])}", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACT_DIR, "predictions.png"), dpi=180)
    plt.close()


def extract_digit_fragments(photo_path):
    image = cv2.imread(photo_path)
    if image is None:
        return []

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        41,
        9,
    )
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    height, width = binary.shape
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if x < width * 0.01 or area < 80 or h < height * 0.18 or w < width * 0.005:
            continue
        boxes.append((x, y, w, h))

    boxes = sorted(boxes, key=lambda box: box[0])
    fragments = []
    for x, y, w, h in boxes:
        pad = int(max(w, h) * 0.18)
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(width, x + w + pad)
        y1 = min(height, y + h + pad)
        crop = binary[y0:y1, x0:x1]
        side = max(crop.shape)
        square = np.zeros((side, side), dtype=np.uint8)
        top = (side - crop.shape[0]) // 2
        left = (side - crop.shape[1]) // 2
        square[top : top + crop.shape[0], left : left + crop.shape[1]] = crop
        resized = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)
        fragments.append({"box": (x0, y0, x1, y1), "image": resized})

    return fragments


def save_photo_report(model):
    if not os.path.exists(PHOTO_PATH):
        return

    fragments = extract_digit_fragments(PHOTO_PATH)
    if not fragments:
        return

    source = cv2.imread(PHOTO_PATH)
    annotated = source.copy()
    rows = []

    fig, axes = plt.subplots(1, len(fragments), figsize=(12, 2.2))
    if len(fragments) == 1:
        axes = [axes]

    for index, (fragment, ax) in enumerate(zip(fragments, axes)):
        x0, y0, x1, y1 = fragment["box"]
        image_28 = fragment["image"]
        tensor = torch.tensor((image_28.astype("float32") / 255.0).reshape(1, 1, 28, 28).tolist())
        with torch.no_grad():
            probs = model(tensor)[0].tolist()
        predicted = int(max(range(len(probs)), key=lambda i: probs[i]))
        probability = float(probs[predicted])

        cv2.rectangle(annotated, (x0, y0), (x1, y1), (30, 120, 220), 4)
        cv2.putText(
            annotated,
            str(predicted),
            (x0, max(30, y0 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (30, 120, 220),
            3,
            cv2.LINE_AA,
        )
        ax.imshow(image_28, cmap="gray")
        ax.set_title(f"{predicted}: {probability:.3f}", fontsize=9)
        ax.axis("off")

        rows.append(
            " & ".join(
                [str(index + 1), str(predicted)]
                + [f"{value:.4f}" for value in probs]
            )
            + r" \\"
        )

    cv2.imwrite(os.path.join(ARTIFACT_DIR, "photo_annotated.png"), annotated)
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACT_DIR, "photo_preprocessed.png"), dpi=180)
    plt.close()

    with open(os.path.join(ARTIFACT_DIR, "photo_results.tex"), "w", encoding="utf-8") as file:
        file.write("\\begin{tabular}{|c|c|*{10}{c|}}\n")
        file.write("\\hline\n")
        file.write("Фрагмент & Ответ & 0 & 1 & 2 & 3 & 4 & 5 & 6 & 7 & 8 & 9 \\\\\n")
        file.write("\\hline\n")
        for row in rows:
            file.write(row + "\n")
            file.write("\\hline\n")
        file.write("\\end{tabular}\n")


def main():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    train_data_full = MnistDataset(x_train, y_train)
    test_data = MnistDataset(x_test, y_test)

    generator = torch.Generator().manual_seed(SEED)
    train_data, val_data = random_split(train_data_full, [50000, 10000], generator=generator)
    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

    model = MLP()
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    num_epochs = 20
    val_losses = []

    with open(os.path.join(ARTIFACT_DIR, "training_log.txt"), "w", encoding="utf-8") as log:
        for epoch in range(num_epochs):
            train_epoch(model, train_loader, optimizer, loss_fn)
            val_loss = evaluate_model(model, val_loader, loss_fn)
            val_losses.append(val_loss)
            line = f"Epoch {epoch + 1}, Validation Loss: {val_loss:.4f}"
            print(line)
            log.write(line + "\n")

        y_pred = predict(model, test_loader)
        accuracy = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        log.write(f"Точность: {accuracy:.4f}\n")
        log.write("Матрица ошибок:\n")
        log.write(np.array2string(cm) + "\n")
        print(f"Точность: {accuracy:.4f}")

    save_loss_plot(val_losses)
    save_confusion_matrix_plot(cm)
    save_predictions_plot(model, test_loader)
    save_photo_report(model)


if __name__ == "__main__":
    main()
