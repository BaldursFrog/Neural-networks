import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from keras.datasets import mnist


ARTIFACT_DIR = "artifacts"
PHOTO_PATH = "photo.jpg"


def extract_digit_fragments(photo_path):
    image = cv2.imread(photo_path)
    if image is None:
        raise FileNotFoundError(photo_path)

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

    fragments = []
    for x, y, w, h in sorted(boxes, key=lambda box: box[0]):
        pad = int(max(w, h) * 0.22)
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


def train_model():
    (x_train, y_train), _ = mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_train = x_train.reshape((-1, 28 * 28))

    tf.random.set_seed(42)
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28 * 28,)),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(10, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate=0.01),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(x_train, y_train, epochs=5, batch_size=128, verbose=0)
    return model


def main():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    fragments = extract_digit_fragments(PHOTO_PATH)
    model = train_model()

    source = cv2.imread(PHOTO_PATH)
    annotated = source.copy()
    rows = []

    fig, axes = plt.subplots(1, len(fragments), figsize=(12, 2.2))
    if len(fragments) == 1:
        axes = [axes]

    for index, (fragment, ax) in enumerate(zip(fragments, axes)):
        x0, y0, x1, y1 = fragment["box"]
        image_28 = fragment["image"]
        probs = model.predict((image_28.astype("float32") / 255.0).reshape(1, 784), verbose=0)[0]
        predicted = int(np.argmax(probs))
        probability = float(probs[predicted])

        cv2.rectangle(annotated, (x0, y0), (x1, y1), (30, 120, 220), 4)
        cv2.putText(
            annotated,
            str(predicted),
            (x0, max(35, y0 - 10)),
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
            " & ".join([str(index + 1), str(predicted)] + [f"{value:.4f}" for value in probs])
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

    print(f"processed fragments: {len(fragments)}")


if __name__ == "__main__":
    main()
