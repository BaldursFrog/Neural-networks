from __future__ import annotations

BINARY_INPUTS = [(0, 0), (0, 1), (1, 0), (1, 1)]
BIPOLAR_INPUTS = [(-1, -1), (-1, 1), (1, -1), (1, 1)]


def threshold_activation(net: float, theta: float, low: int = 0, high: int = 1) -> int:
    return high if net >= theta else low


def _single_neuron_table(
    inputs: list[tuple[int, int]],
    w1: float,
    w2: float,
    theta: float,
    low: int = 0,
    high: int = 1,
) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    for x1, x2 in inputs:
        net = x1 * w1 + x2 * w2
        y = threshold_activation(net, theta, low=low, high=high)
        rows.append({"x1": x1, "x2": x2, "net": net, "y": y})
    return rows


def _print_single_neuron_result(
    title: str,
    rows: list[dict[str, float | int]],
    w1: float,
    w2: float,
    theta: float,
) -> None:
    print(title)
    print(f"Веса: w1 = {w1}, w2 = {w2}, порог = {theta}")
    print(" x1  x2   net   y")
    for row in rows:
        print(f"{row['x1']:>3} {row['x2']:>3} {row['net']:>5} {row['y']:>3}")
    print()


def McCulloch_Pitts_OR(w1: float = 1.0, w2: float = 1.0, theta: float = 0.5) -> list[dict[str, float | int]]:
    rows = _single_neuron_table(BINARY_INPUTS, w1, w2, theta)
    _print_single_neuron_result(
        'Нейрон МакКаллока-Питтса для "OR"',
        rows,
        w1,
        w2,
        theta,
    )
    return rows


def McCulloch_Pitts_AND(w1: float = 1.0, w2: float = 1.0, theta: float = 2.0) -> list[dict[str, float | int]]:
    rows = _single_neuron_table(BINARY_INPUTS, w1, w2, theta)
    _print_single_neuron_result(
        'Нейрон МакКаллока-Питтса для "AND"',
        rows,
        w1,
        w2,
        theta,
    )
    return rows


def McCulloch_Pitts_AND_bipolar(
    w1: float = 1.0,
    w2: float = 1.0,
    theta: float = 1.0,
) -> list[dict[str, float | int]]:
    rows = _single_neuron_table(BIPOLAR_INPUTS, w1, w2, theta, low=-1, high=1)
    _print_single_neuron_result(
        'Нейрон МакКаллока-Питтса для биполярного "AND"',
        rows,
        w1,
        w2,
        theta,
    )
    return rows


def McCulloch_Pitts_XOR(theta: float = 1.0) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    for x1, x2 in BINARY_INPUTS:
        h1_net = 1 * x1 + (-1) * x2
        h2_net = (-1) * x1 + 1 * x2
        h1 = threshold_activation(h1_net, theta)
        h2 = threshold_activation(h2_net, theta)
        y_net = 1 * h1 + 1 * h2
        y = threshold_activation(y_net, theta)
        rows.append(
            {
                "x1": x1,
                "x2": x2,
                "h1": h1,
                "h2": h2,
                "y_net": y_net,
                "y": y,
            }
        )

    print('Двухслойный перцептрон для "XOR"')
    print(
        "Скрытый слой: h1=(1,-1), h2=(-1,1), "
        "выходной слой: (1,1), порог=1"
    )
    print(" x1  x2  h1  h2  y")
    for row in rows:
        print(f"{row['x1']:>3} {row['x2']:>3} {row['h1']:>3} {row['h2']:>3} {row['y']:>3}")
    print()
    return rows


def verify_expected_outputs() -> None:
    assert [row["y"] for row in McCulloch_Pitts_OR()] == [0, 1, 1, 1]
    assert [row["y"] for row in McCulloch_Pitts_AND()] == [0, 0, 0, 1]
    assert [row["y"] for row in McCulloch_Pitts_AND_bipolar()] == [-1, -1, -1, 1]
    assert [row["y"] for row in McCulloch_Pitts_XOR()] == [0, 1, 1, 0]


def run_all_demos() -> None:
    McCulloch_Pitts_OR()
    McCulloch_Pitts_AND()
    McCulloch_Pitts_AND_bipolar()
    McCulloch_Pitts_XOR()


if __name__ == "__main__":
    verify_expected_outputs()
