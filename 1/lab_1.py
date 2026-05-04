import time

import matplotlib.pyplot as plt
import numpy as np


def direct_dft(x):
    n = len(x)
    k = np.arange(n)
    exponent = np.exp(-1j * 2 * np.pi / n * np.outer(k, k))
    return x @ exponent


def inverse_direct_dft(x):
    n = len(x)
    k = np.arange(n)
    exponent = np.exp(1j * 2 * np.pi / n * np.outer(k, k))
    return (x @ exponent) / n


def harmonic_signal(amplitude, frequency, phase, periods, sample_factor):
    period = 1 / frequency
    nyquist_frequency = 2 * frequency
    sample_frequency = sample_factor * nyquist_frequency
    dt = 1 / sample_frequency
    observation_time = periods * period
    t = np.arange(0, observation_time, dt)
    y = amplitude * np.cos(2 * np.pi * frequency * t + phase)
    return t, y, sample_frequency


def plot_lab_1_1():
    t, y, sample_frequency = harmonic_signal(
        amplitude=1.0,
        frequency=1000.0,
        phase=0.0,
        periods=4,
        sample_factor=16,
    )
    spectrum = direct_dft(y)
    restored = inverse_direct_dft(spectrum)
    frequencies = np.arange(len(y)) * sample_frequency / len(y)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(t, np.real(y), "r")
    axes[0, 0].set_title("Исходный сигнал, действительная часть")
    axes[0, 0].set_xlabel("Время, с")
    axes[0, 0].set_ylabel("Амплитуда")

    axes[0, 1].plot(t, np.imag(y), "b")
    axes[0, 1].set_title("Исходный сигнал, мнимая часть")
    axes[0, 1].set_xlabel("Время, с")
    axes[0, 1].set_ylabel("Амплитуда")

    axes[1, 0].plot(t, np.real(restored), "r")
    axes[1, 0].set_title("Восстановленный сигнал, действительная часть")
    axes[1, 0].set_xlabel("Время, с")
    axes[1, 0].set_ylabel("Амплитуда")

    axes[1, 1].plot(t, np.imag(restored), "b")
    axes[1, 1].set_title("Восстановленный сигнал, мнимая часть")
    axes[1, 1].set_xlabel("Время, с")
    axes[1, 1].set_ylabel("Амплитуда")
    fig.tight_layout()
    fig.savefig("figures/lab_1_1_signal.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(frequencies, np.abs(spectrum) ** 2, "r")
    ax.set_title("Спектр гармонического сигнала")
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("|Y(f)|^2")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig("figures/lab_1_1_spectrum.png", dpi=200)
    plt.close(fig)


def signals_by_interval(frequency=2000.0, observation_time=0.004, sample_factor=16):
    sample_frequency = sample_factor * 2 * frequency
    t = np.arange(0, observation_time, 1 / sample_frequency)
    return t, np.sin(2 * np.pi * frequency * t), np.cos(2 * np.pi * frequency * t), sample_frequency


def signals_by_points(frequency=2000.0, points=128, periods=4):
    observation_time = periods / frequency
    t = np.linspace(0, observation_time, points, endpoint=False)
    sample_frequency = points / observation_time
    return t, np.sin(2 * np.pi * frequency * t), np.cos(2 * np.pi * frequency * t), sample_frequency


def plot_discretization():
    datasets = [
        ("interval", "Заданный интервал наблюдения", signals_by_interval()),
        ("points", "Заданное количество точек", signals_by_points()),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(10, 7))
    for ax, (_, title, (t, sin_signal, cos_signal, _)) in zip(axes, datasets):
        ax.plot(t, sin_signal, "r", marker="o", markersize=3, label="sin")
        ax.plot(t, cos_signal, "b", marker="s", markersize=3, label="cos")
        ax.set_title(title)
        ax.set_xlabel("Время, с")
        ax.set_ylabel("Амплитуда")
        ax.grid(True)
        ax.legend()
    fig.tight_layout()
    fig.savefig("figures/discretization.png", dpi=200)
    plt.close(fig)


def plot_fft_comparison():
    t, sin_signal, cos_signal, sample_frequency = signals_by_points(points=128)
    frequencies = np.arange(len(t)) * sample_frequency / len(t)

    for name, signal in [("sin", sin_signal), ("cos", cos_signal)]:
        dft = direct_dft(signal)
        fft = np.fft.fft(signal)

        fig, axes = plt.subplots(3, 2, figsize=(12, 9))
        values = [
            (np.real(dft), np.real(fft), "Действительная часть"),
            (np.imag(dft), np.imag(fft), "Мнимая часть"),
            (np.abs(dft) ** 2, np.abs(fft) ** 2, "Квадрат модуля"),
        ]
        for row, (left, right, title) in enumerate(values):
            axes[row, 0].plot(frequencies, left, "r")
            axes[row, 0].set_title(f"{title}: прямое ДПФ")
            axes[row, 0].grid(True)
            axes[row, 1].plot(frequencies, right, "b")
            axes[row, 1].set_title(f"{title}: np.fft.fft")
            axes[row, 1].grid(True)
        for ax in axes[-1]:
            ax.set_xlabel("Частота, Гц")
        fig.tight_layout()
        fig.savefig(f"figures/fft_comparison_{name}.png", dpi=200)
        plt.close(fig)


def measure_processing_time():
    rows = []
    for s in range(7, 13):
        n = 2**s
        rng = np.random.default_rng(1000 + s)
        signal = rng.random(n)

        start = time.process_time()
        direct_dft(signal)
        dft_time = time.process_time() - start

        start = time.process_time()
        np.fft.fft(signal)
        fft_time = time.process_time() - start

        rows.append((s, n, dft_time, fft_time))
    return rows


def plot_processing_time(rows):
    sizes = [row[1] for row in rows]
    dft_times = [row[2] for row in rows]
    fft_times = [row[3] for row in rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sizes, dft_times, "r-o", label="Прямое ДПФ")
    ax.plot(sizes, fft_times, "b-s", label="БПФ np.fft.fft")
    ax.set_title("Зависимость времени обработки от размерности")
    ax.set_xlabel("Размерность массива N")
    ax.set_ylabel("CPU-время, с")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.grid(True, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig("figures/processing_time.png", dpi=200)
    plt.close(fig)

    with open("timing_table.tex", "w", encoding="utf-8") as table:
        for s, n, dft_time, fft_time in rows:
            ratio = dft_time / fft_time if fft_time else np.inf
            table.write(f"{s} & {n} & {dft_time:.6f} & {fft_time:.6f} & {ratio:.1f}\\\\\n")


def activation_step(v):
    return np.where(v <= 0, 0, 1)


def activation_linear_threshold(v):
    return np.clip((v + 1) / 2, 0, 1)


def activation_sigmoid(v, alpha=1):
    return 1 / (1 + np.exp(-alpha * v))


def activation_tanh(v, alpha=1):
    return np.tanh(alpha * v)


def plot_activation_functions():
    v = np.linspace(-5, 5, 500)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    functions = [
        (activation_step(v), "Единичный скачок"),
        (activation_linear_threshold(v), "Линейный порог"),
        (activation_sigmoid(v, alpha=1.5), "Логистическая сигмоида"),
        (activation_tanh(v, alpha=1.5), "Гиперболический тангенс"),
    ]
    for ax, (values, title) in zip(axes.ravel(), functions):
        ax.plot(v, values, "r")
        ax.set_title(title)
        ax.set_xlabel("v")
        ax.set_ylabel("y(v)")
        ax.grid(True)
    fig.tight_layout()
    fig.savefig("figures/activation_functions.png", dpi=200)
    plt.close(fig)


def plot_sigmoid_derivative():
    alpha = 1.5
    v = np.linspace(-6, 6, 800)
    sigmoid = activation_sigmoid(v, alpha)
    analytical = alpha * sigmoid * (1 - sigmoid)
    numerical = np.gradient(sigmoid, v)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(v, analytical, "r", label="Теоретическая производная")
    ax.plot(v, numerical, "b--", label="Численная производная")
    ax.set_title("Производная логистической сигмоиды")
    ax.set_xlabel("v")
    ax.set_ylabel("dy/dv")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig("figures/sigmoid_derivative.png", dpi=200)
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
    import os

    os.makedirs("figures", exist_ok=True)
    plot_lab_1_1()
    plot_discretization()
    plot_fft_comparison()
    rows = measure_processing_time()
    plot_processing_time(rows)
    plot_activation_functions()
    plot_sigmoid_derivative()


if __name__ == "__main__":
    main()
