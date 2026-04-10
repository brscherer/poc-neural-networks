from __future__ import annotations

import math
import random
from typing import List, Sequence


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def sigmoid_derivative_from_output(output: float) -> float:
    return output * (1.0 - output)


class NeuralNetwork:
    """A 2-2-1 neural network trained with gradient descent."""

    def __init__(self, seed: int = 1) -> None:
        rng = random.Random(seed)
        self.training_rng = random.Random(seed + 100)
        self.hidden_weights = [
            [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)],
            [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)],
        ]
        self.hidden_biases = [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)]

        self.output_weights = [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)]
        self.output_bias = rng.uniform(-1.0, 1.0)

    def forward(self, inputs: Sequence[float]) -> dict:
        hidden_raw = []
        hidden_outputs = []

        for neuron_index in range(2):
            weighted_sum = (
                inputs[0] * self.hidden_weights[neuron_index][0]
                + inputs[1] * self.hidden_weights[neuron_index][1]
                + self.hidden_biases[neuron_index]
            )
            hidden_raw.append(weighted_sum)
            hidden_outputs.append(sigmoid(weighted_sum))

        output_raw = (
            hidden_outputs[0] * self.output_weights[0]
            + hidden_outputs[1] * self.output_weights[1]
            + self.output_bias
        )
        prediction = sigmoid(output_raw)

        return {
            "inputs": list(inputs),
            "hidden_raw": hidden_raw,
            "hidden_outputs": hidden_outputs,
            "output_raw": output_raw,
            "prediction": prediction,
        }

    def train(
        self,
        samples: Sequence[Sequence[float]],
        targets: Sequence[float],
        epochs: int = 10_000,
        learning_rate: float = 0.7,
    ) -> List[dict]:
        history = []
        pairs = list(zip(samples, targets))

        for epoch in range(1, epochs + 1):
            total_loss = 0.0
            self.training_rng.shuffle(pairs)

            for inputs, target in pairs:
                cache = self.forward(inputs)
                prediction = cache["prediction"]
                hidden_outputs = cache["hidden_outputs"]

                error = prediction - target
                total_loss += error ** 2

                output_delta = error * sigmoid_derivative_from_output(prediction)

                hidden_deltas = []
                for hidden_index in range(2):
                    hidden_delta = (
                        output_delta
                        * self.output_weights[hidden_index]
                        * sigmoid_derivative_from_output(hidden_outputs[hidden_index])
                    )
                    hidden_deltas.append(hidden_delta)

                for hidden_index in range(2):
                    self.output_weights[hidden_index] -= (
                        learning_rate * output_delta * hidden_outputs[hidden_index]
                    )
                self.output_bias -= learning_rate * output_delta

                for hidden_index in range(2):
                    for input_index in range(2):
                        self.hidden_weights[hidden_index][input_index] -= (
                            learning_rate
                            * hidden_deltas[hidden_index]
                            * inputs[input_index]
                        )
                    self.hidden_biases[hidden_index] -= learning_rate * hidden_deltas[
                        hidden_index
                    ]

            if epoch == 1 or epoch % 1000 == 0 or epoch == epochs:
                history.append(
                    {
                        "epoch": epoch,
                        "loss": total_loss / len(samples),
                    }
                )

        return history

    def predict(self, inputs: Sequence[float]) -> float:
        return self.forward(inputs)["prediction"]
