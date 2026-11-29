# Glossary

Plain-language definitions of terms used in this lab. New terms get added as they come up.

## Neural network basics
- **Neuron:** one number inside the network. Its value for a given input is its activation (0 means "off").
- **Activation strength:** how big a neuron's number is. 0 = off, bigger = firing harder. There's no fixed maximum, so compare a neuron with itself on other inputs.
- **Layer:** a group of neurons that all work at the same time. It takes the numbers from the layer before and turns them into a new set of numbers for the next layer.
- **Activation vector:** all the neuron values in one layer, written as one list. That list is an arrow pointing somewhere; concepts are directions it can point.
- **Weights:** the learned numbers on the connections. Each neuron has one row of weights that says how much it listens to each number coming in.
- **Bias:** one extra learned number per neuron, added at the end. A negative bias works like a threshold (small values get cut off).
- **ReLU:** the simplest "squash" step: negative numbers become 0, positive numbers pass through unchanged.
- One neuron's maths: dot product of the incoming numbers with its row of weights, plus its bias, then ReLU (`W·x + b`, then ReLU).

## The model
- **Token:** a word or piece of a word. The model only sees these, as numbers. A leading space is part of the token (`" love"` is one token).
- **BOS:** an extra "start" token (`<|endoftext|>`) that TransformerLens adds at the front. Position 0.
- **Layer / block (in GPT-2):** one of GPT-2 small's 12 processing steps, stacked in order. Each block has an attention part and a neuron layer (MLP) inside.
- **Residual stream:** the running "notes" for each token: 768 numbers that every layer reads from and adds to.
- **Activation:** the numbers inside the model at one moment. The residual stream is one kind.

## Attention
- **Attention:** how a token gathers information from earlier tokens.
- **Head:** one attention unit. Each layer has 12, each looking for something different.
- **Query / key:** the token doing the looking / the token being looked at.
- **Attention weight:** how much of its focus a query gives to one key. The weights in a row add up to 100%.

## Tools
- **TransformerLens:** the library that rebuilds GPT-2 with named places you can reach into.
- **Hook point / hook:** a named place inside the model (e.g. `blocks.6.hook_resid_pre`) / your function attached there, which can read or change the activation.
- **Cache:** a saved copy of all the activations from one run (`run_with_cache`).
- **Harness:** the setup that runs an experiment the same way every time and records it.

## Maths
- **Vector:** a list of numbers, pictured as an arrow pointing to a spot. Each token's notes are a vector of 768 numbers ("meaning space" has 768 directions).
- **Norm:** the length of a vector. Pythagoras, extended to any number of entries: √(x² + y² + …).
- **Dot product:** multiply two lists number by number, then add it all up. One number out. Big when the two arrows point the same way, 0 when they're at 90°, negative when they point apart.
- **Vector subtraction:** subtract number by number; `a − b` is the arrow from b to a.

## Experiments
- **Direction:** a list of 768 numbers pointing "toward" a meaning, like love − hate.
- **Steering:** adding a direction to the residual stream to push the model's output.
