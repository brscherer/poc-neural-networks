from neural_network import NeuralNetwork


def main() -> None:
    samples = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ]
    targets = [0.0, 1.0, 1.0, 0.0]

    network = NeuralNetwork(seed=1)
    history = network.train(
        samples=samples,
        targets=targets,
        epochs=10_000,
        learning_rate=0.7,
    )

    print("Training checkpoints")
    for item in history:
        print(f"epoch={item['epoch']:>5} loss={item['loss']:.6f}")

    print("\nPredictions after training")
    for inputs, target in zip(samples, targets):
        prediction = network.predict(inputs)
        print(
            f"inputs={inputs} target={target:.0f} prediction={prediction:.4f} "
            f"classified={round(prediction)}"
        )

    print("\nKey idea")
    print(
        "The network starts with random weights, makes a prediction, measures "
        "error, and nudges the weights to reduce that error. Repeating this "
        "many times is learning."
    )


if __name__ == "__main__":
    main()
