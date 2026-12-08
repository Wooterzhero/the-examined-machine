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
- **Kernel:** the hidden Python program behind a notebook. Shift+Enter sends a cell to it; it runs the code and keeps everything you've made (model, caches, variables). A new kernel starts empty, so rerun the cells from the top. An open kernel with the model loaded holds GPU memory until `lab stop`.
- **Harness:** the setup that runs an experiment the same way every time and records it.

## Python
- **Boolean:** a value that is either `True` or `False`. Nothing in between.
- **Comparison:** a question about two values, such as `x > 2`. The answer is a boolean.
- **Condition:** the boolean an `if` looks at to decide whether its block runs.
- **Block:** the indented lines under an `if`, a `for` or a `def`. They belong to that line.
- **Function:** a named recipe. You give it inputs, it runs its lines, and `return` hands back the result.
- **return:** the line that ends a function and hands a value back to whoever called it.
- **List:** many values in order, written in square brackets.
- **Index:** a value's position in a list. Counting starts at 0.
- **Slice:** a stretch of a list: `xs[1:3]` starts at position 1 and stops before position 3.
- **Loop:** lines that run once for each item in a list.
- **List comprehension:** a loop written inside square brackets that builds a new list.

## Maths
- **Vector:** a list of numbers, pictured as an arrow pointing to a spot. Each token's notes are a vector of 768 numbers ("meaning space" has 768 directions).
- **Norm:** the length of a vector. Pythagoras, extended to any number of entries: √(x² + y² + …).
- **Dot product:** multiply two lists number by number, then add it all up. One number out. Big when the two arrows point the same way, 0 when they're at 90°, negative when they point apart.
- **Tensor:** PyTorch's container for numbers, in any shape: one number (`[]`), a row (`[768]`), a grid (`[9, 768]`), or more directions. Like a list, but fast, done all at once, and able to live on the GPU. Every number the model makes is stored in one.
- **Shape:** how many numbers a tensor has in each direction, e.g. `[9, 768]` = 9 rows of 768.
- **Vector subtraction:** subtract number by number; `a − b` is the arrow from b to a.
- **Length:** another word for the norm: how long the arrow is.
- **Perpendicular:** at a right angle. Two perpendicular arrows have a dot product of 0: they share nothing.
- **Unit vector:** an arrow of length 1. Divide a vector by its length to get one. It keeps the direction only.
- **Cosine similarity:** the dot product of two unit vectors. 1 means same direction, 0 unrelated, -1 opposite.
- **Projection:** how far one arrow reaches along another direction: its dot product with that direction's unit vector.

## Experiments
- **Direction:** a list of 768 numbers pointing "toward" a meaning, like love − hate.
- **Steering:** adding a direction to the residual stream to push the model's output.
- **Probe:** a direction you compare activations with, plus a threshold. It turns a list of numbers into a yes or no.
- **Threshold:** the cut-off a score is compared with to make a yes or no.
- **White-box monitoring:** watching a model's internal numbers while it works, not only the words it writes.

## Features
- **Feature:** one clean idea the model tracks, like "French text" or "talking about dogs". Each feature is a direction in the 768-number space.
- **Superposition:** the model tracks far more ideas than it has numbers (768), so ideas share space. One neuron then fires for several unrelated things, which makes it hard to read.
- **Antipodal pair:** two concepts stored as exact opposites: one as +1, the other as -1, in a single number.
- **Interference:** the error you get when two concepts that share space are switched on together.
- **Sparse:** mostly off. A sparse concept is rarely present, so it rarely collides with the others.
- **Polysemantic:** a neuron that fires for several unrelated things.
- **Sparse autoencoder (SAE):** a second, small network trained on the model's activations. It spreads the 768 numbers out into many more slots (often 16,000+), only a few of which may be on at once ("sparse"), then rebuilds the original 768 from them ("autoencoder"). Each slot tends to become one feature. Like writing down which few notes are playing in a chord. Downside: the rebuild is never perfect, so you're studying a close copy, not the real model.
