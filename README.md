# Neural Network PoC

This project is a small proof of concept built to help you understand how a
neural network works behind the scenes

## What this PoC does

It trains a tiny neural network to learn the XOR pattern:

- `[0, 0] -> 0`
- `[0, 1] -> 1`
- `[1, 0] -> 1`
- `[1, 1] -> 0`

XOR is useful because a single linear model cannot solve it well, but a neural
network with a hidden layer can. That makes it a good teaching example.

The demo shuffles the training samples each epoch so the tiny model converges
more reliably.

## Files

- `neural_network.py`: the model implementation
- `run_demo.py`: runs training and prints results

## Run it

```bash
python3 run_demo.py
```

## Concepts to watch for in the code

### 1. Neurons

Each neuron:

1. receives inputs
2. multiplies them by weights
3. adds a bias
4. applies an activation function

That is what turns raw numbers into a signal the next layer can use.

### 2. Layers

This network has:

- `2` input values
- `2` hidden neurons
- `1` output neuron

The hidden layer helps the network model patterns that are not just straight
lines.

### 3. Forward pass

The `forward()` method is where the network takes inputs and produces a
prediction.

Flow:

1. inputs go into the hidden layer
2. hidden neurons produce outputs
3. those outputs go into the final neuron
4. the final neuron produces a prediction between `0` and `1`

### 4. Loss

Loss tells the network how wrong it is.

This PoC uses squared error:

`loss = (prediction - target)^2`

### 5. Backpropagation

Backpropagation is how the network figures out which weights caused the error.

In this PoC:

1. calculate output error
2. compute how much each neuron contributed
3. adjust weights and biases a little

### 6. Learning rate

The learning rate controls how big each weight update is.

- too large: training can become unstable
- too small: learning can be very slow

## A 5-minute presentation structure

You can explain it like this:

1. A neural network is a function made of layers of simple math units called
   neurons.
2. Each neuron multiplies inputs by weights, adds a bias, and passes the result
   through an activation function.
3. The network makes a prediction in the forward pass.
4. We compare the prediction to the expected answer using a loss function.
5. Backpropagation tells us how to adjust weights to reduce the loss.
6. Repeating this over many examples is training.

## Suggested talking points

- Weights represent what the model has learned.
- Bias helps shift the neuron's behavior.
- Activation functions add non-linearity.
- Hidden layers help detect more complex patterns.
- Training is repeated error correction, not magic.

## Next steps if you want to go one step further

- print intermediate neuron values inside `forward()`
- change the number of hidden neurons
- try a different learning rate
- replace XOR with another tiny dataset
