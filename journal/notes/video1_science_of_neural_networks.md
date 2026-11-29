# Learning: The Science of Neural Networks

*(Intro to Mechanistic Interpretability)* · 11/28/26

Typed up from my handwritten notes. Video: https://www.youtube.com/watch?v=ZCxQ_IhMHPY

---

## 01 | Monosemanticity vs Polysemanticity in neural nets

*0:00 to 15:00*

**Neuron** — is 1 number that is part of a layer in a network.
↳ *Most basic element in a neural network.*

**Layer** — a column of neurons that all compute (activate). Data passes through the layers.

```
            layer
           ┌─────┐
   o       │  o  │   o
   o       │  o  │   o     o
   o  ───  │  o  │   o     o
   o       │  o  │   o     o
           │  o  │   o
           │  o  │   o
           └─────┘
  input                   output
```

**Strength** — how high the number is. It isn't a percentage, and 1 is not the maximum. Its strength is relative to its normal output for other inputs.

> **Dot product**
> Takes two lists of numbers that are the same length and gives you 1 number.
> The two lists here: the input values + the neuron's weights.

```
  input
    │
    ▼
[ W x + b ]  =  Linear transformation (affine)
                      │
                    THEN
                      ▼
                Non-linear transformation  =  final activation of this neuron
                      │
                most common
                      ▼
                    ReLU
```

**ReLU** — any negative value to 0, and lets any positive value pass through.

★ This process is happening to all the neurons in the layer.

---

**Monosemantic** — one neuron, one meaning.

**Polysemantic** — one neuron that fires for several unrelated things.

`[ 1 ]`

---

**Activation vector** — the value of every neuron in a layer, written down as 1 list.

## 02 | Antipodal Pairs

*Intro to superposition · from 15:02*

-

`[ 2 ]`

---

### Fixes after review (with Claude)

- The title says "Mechanistic" interpretability. My paper notes say "Mechanical".
- In `W x + b`: `x` = the input, `W` = the weights, `b` = the bias.
