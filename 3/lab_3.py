import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


SEED = 46
OUT_DIR = "figures"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_function_dataset(m=100, noise=0.0, random_targets=False):
    x = torch.linspace(0.0, 1.0, 21)
    if random_targets:
        p = torch.rand(m, 21)
        t = 0.1 + 0.9 * torch.rand(m, 3)
        return p, t, x

    c = 0.1 + 0.9 * torch.rand(m, 1)
    a = 0.1 + 0.9 * torch.rand(m, 1)
    s = 0.1 + 0.9 * torch.rand(m, 1)
    t = torch.cat([c, a, s], dim=1)
    p = c * torch.exp(-((x.unsqueeze(0) - a) ** 2) / s)
    if noise > 0:
        p = p + noise * torch.rand_like(p)
    return p, t, x


class FeedForwardNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(21, 32),
            nn.Sigmoid(),
            nn.Linear(32, 16),
            nn.Sigmoid(),
            nn.Linear(16, 3),
        )

    def forward(self, x):
        return self.net(x)


def train_model(x_train, y_train, max_iter=1000, goal=0.01):
    model = FeedForwardNet()
    criterion = nn.MSELoss(reduction="sum")
    adam = torch.optim.Adam(model.parameters(), lr=0.01)
    history = []

    for _ in range(2000):
        adam.zero_grad()
        loss = criterion(model(x_train), y_train)
        loss.backward()
        adam.step()
        history.append(float(loss.detach()))
        if history[-1] <= goal:
            return model, history

    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=0.8,
        max_iter=1,
        history_size=50,
        line_search_fn="strong_wolfe",
    )

    for _ in range(max_iter):
        def closure():
            optimizer.zero_grad()
            loss = criterion(model(x_train), y_train)
            loss.backward()
            return loss

        loss = optimizer.step(closure)
        current = float(loss.detach())
        history.append(current)
        if current <= goal:
            break

    return model, history


def regression_stats(target, actual):
    target_np = np.array(target.detach().cpu().tolist())
    actual_np = np.array(actual.detach().cpu().tolist())
    k, b = np.polyfit(target_np, actual_np, 1)
    r = np.corrcoef(target_np, actual_np)[0, 1]
    return float(k), float(b), float(r)


def evaluate(model, x_test, y_test):
    with torch.no_grad():
        pred = model(x_test)
    mse = torch.mean((pred - y_test) ** 2, dim=0)
    mae = torch.mean(torch.abs(pred - y_test), dim=0)
    stats = [regression_stats(y_test[:, i], pred[:, i]) for i in range(3)]
    return pred, np.array(mse.detach().cpu().tolist()), np.array(mae.detach().cpu().tolist()), stats


def save_training_plot(history, filename, title):
    plt.figure(figsize=(7.5, 4.6))
    plt.semilogy(range(1, len(history) + 1), history, color="#1f77b4", linewidth=1.8)
    plt.axhline(0.01, color="#d62728", linestyle="--", linewidth=1.2, label="Цель 0.01")
    plt.xlabel("Номер эпохи")
    plt.ylabel("SSE")
    plt.title(title, fontweight="normal")
    plt.grid(True, which="both", linewidth=0.4, alpha=0.45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, filename), dpi=220)
    plt.close()


def save_regression_plot(y_true, y_pred, idx, filename, param_name):
    target = np.array(y_true[:, idx].detach().cpu().tolist())
    actual = np.array(y_pred[:, idx].detach().cpu().tolist())
    k, b, r = regression_stats(y_true[:, idx], y_pred[:, idx])
    xs = np.linspace(0.0, 1.05, 100)

    plt.figure(figsize=(5.8, 5.0))
    plt.scatter(target, actual, s=22, alpha=0.75, label="Точки")
    plt.plot(xs, xs, color="#2ca02c", linewidth=1.4, label="A = T")
    plt.plot(xs, k * xs + b, color="#d62728", linewidth=1.4, label="Линейная аппроксимация")
    plt.xlabel("T")
    plt.ylabel("A")
    plt.title(f"{param_name}: A = {k:.4f}T + {b:.4f}, R = {r:.4f}", fontweight="normal")
    plt.xlim(0.0, 1.05)
    plt.ylim(0.0, 1.05)
    plt.grid(True, linewidth=0.4, alpha=0.45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, filename), dpi=220)
    plt.close()


def save_noise_summary(noise_rows):
    labels = [row["noise"] for row in noise_rows]
    x = np.arange(len(labels))
    width = 0.25
    mae = np.array([row["mae"] for row in noise_rows])

    plt.figure(figsize=(7.5, 4.8))
    for i, name in enumerate(["C", "A", "S"]):
        plt.bar(x + (i - 1) * width, mae[:, i], width=width, label=name)
    plt.xticks(x, [str(v) for v in labels])
    plt.xlabel("Верхняя граница равномерного шума")
    plt.ylabel("MAE")
    plt.title("Влияние шума на среднюю абсолютную ошибку", fontweight="normal")
    plt.grid(True, axis="y", linewidth=0.4, alpha=0.45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "noise_mae.png"), dpi=220)
    plt.close()


def main():
    set_seed(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)

    results = []
    train_x, train_y, grid = make_function_dataset(m=100, noise=0.0)
    model, history = train_model(train_x, train_y)
    torch.save(model.state_dict(), "nn1_pytorch.pt")
    save_training_plot(history, "training_clean.png", "Обучение нейронной сети без шума")

    test_x, test_y, _ = make_function_dataset(m=100, noise=0.0)
    pred, mse, mae, stats = evaluate(model, test_x, test_y)
    for idx, name in enumerate(["C", "A", "S"]):
        save_regression_plot(test_y, pred, idx, f"regression_{name}.png", name)

    sample_c, sample_a, sample_s = 0.2, 0.8, 0.7
    sample = sample_c * torch.exp(-((grid - sample_a) ** 2) / sample_s)
    with torch.no_grad():
        sample_pred = np.array(model(sample.unsqueeze(0)).squeeze(0).detach().cpu().tolist())

    results.append({
        "name": "clean",
        "epochs": len(history),
        "final_sse": history[-1],
        "mse": mse,
        "mae": mae,
        "stats": stats,
        "sample": sample_pred,
    })

    noise_rows = []
    for noise in [0.01, 0.05, 0.1, 0.2]:
        set_seed(SEED + int(noise * 1000))
        tr_x, tr_y, _ = make_function_dataset(m=100, noise=noise)
        noisy_model, noisy_history = train_model(tr_x, tr_y)
        te_x, te_y, _ = make_function_dataset(m=100, noise=noise)
        noisy_pred, noisy_mse, noisy_mae, noisy_stats = evaluate(noisy_model, te_x, te_y)
        save_training_plot(noisy_history, f"training_noise_{str(noise).replace('.', '_')}.png",
                           f"Обучение при шуме 0-{noise}")
        save_regression_plot(te_y, noisy_pred, 0, f"regression_noise_{str(noise).replace('.', '_')}_C.png",
                             f"C, шум 0-{noise}")
        row = {
            "noise": noise,
            "epochs": len(noisy_history),
            "final_sse": noisy_history[-1],
            "mse": noisy_mse,
            "mae": noisy_mae,
            "stats": noisy_stats,
        }
        noise_rows.append(row)
    save_noise_summary(noise_rows)

    set_seed(SEED + 999)
    rand_x, rand_y, _ = make_function_dataset(m=100, random_targets=True)
    rand_model, rand_history = train_model(rand_x, rand_y, max_iter=1000, goal=0.01)
    rand_test_x, rand_test_y, _ = make_function_dataset(m=100, random_targets=True)
    rand_pred, rand_mse, rand_mae, rand_stats = evaluate(rand_model, rand_test_x, rand_test_y)
    save_training_plot(rand_history, "training_random.png", "Обучение на случайных входах и эталонах")
    save_regression_plot(rand_test_y, rand_pred, 0, "regression_random_C.png", "C, случайные данные")

    with open("results.txt", "w", encoding="utf-8") as f:
        clean = results[0]
        f.write("BASE\n")
        f.write(f"epochs={clean['epochs']}\n")
        f.write(f"final_sse={clean['final_sse']:.6f}\n")
        f.write("mse=" + " ".join(f"{v:.6f}" for v in clean["mse"]) + "\n")
        f.write("mae=" + " ".join(f"{v:.6f}" for v in clean["mae"]) + "\n")
        for name, (k, b, r) in zip(["C", "A", "S"], clean["stats"]):
            f.write(f"reg_{name}=k:{k:.6f},b:{b:.6f},r:{r:.6f}\n")
        f.write("sample=" + " ".join(f"{v:.6f}" for v in clean["sample"]) + "\n\n")

        f.write("NOISE\n")
        for row in noise_rows:
            f.write(
                f"noise={row['noise']}; epochs={row['epochs']}; final_sse={row['final_sse']:.6f}; "
                f"mae={' '.join(f'{v:.6f}' for v in row['mae'])}; "
            )
            f.write(
                "r=" + " ".join(f"{stats[2]:.6f}" for stats in row["stats"]) + "\n"
            )

        f.write("\nRANDOM\n")
        f.write(f"epochs={len(rand_history)}\n")
        f.write(f"final_sse={rand_history[-1]:.6f}\n")
        f.write("mse=" + " ".join(f"{v:.6f}" for v in rand_mse) + "\n")
        f.write("mae=" + " ".join(f"{v:.6f}" for v in rand_mae) + "\n")
        for name, (k, b, r) in zip(["C", "A", "S"], rand_stats):
            f.write(f"reg_{name}=k:{k:.6f},b:{b:.6f},r:{r:.6f}\n")


if __name__ == "__main__":
    main()
