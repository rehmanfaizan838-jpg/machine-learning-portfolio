# Backpropagation: Worked Example

One full backpropagation iteration on a 2–2–2 sigmoid network, derived by hand and checked with NumPy.

Notebook: [`Practical2_Backpropagation.ipynb`](Practical2_Backpropagation.ipynb) (executed). No external dataset.

## Objective

Derive the forward pass, total error, output and hidden deltas, and all eight weight updates for Matt Mazur's numerical example, then repeat the same arithmetic in NumPy.

## Dataset

There is no dataset. The numbers are taken from Matt Mazur's [A Step by Step Backpropagation Example](https://mattmazur.com/2015/03/17/a-step-by-step-backpropagation-example/) (link checked 27 Nov 2026, HTTP 200).

Network: 2 inputs, 2 hidden units, 2 outputs, sigmoid activations throughout, learning rate η = 0.5. Inputs are 0.05 and 0.10. Targets are 0.01 and 0.99. Initial weights and biases are the article's. Biases stay fixed, as in the article.

## Method

- Formulas and derivatives for the step function, sigmoid, tanh, ReLU, leaky ReLU and softmax. Softmax numerical check: z = [2.0, 1.0, 0.1] gives p ≈ [0.659, 0.242, 0.099].
- Forward pass, E_total, output deltas, hidden deltas (using the old output weights) and all eight weight updates. Each step is formula, then substitution, then the value.
- A NumPy cell repeats the same arithmetic, including a 10,000-iteration run printed in the notebook.

## Results

- **E_total = 0.298371109** (E_o1 + E_o2 = 0.274811083 + 0.023560026).
- This matches every digit the article prints for the forward pass, for E_total, and for the first updated weights w5⁺ and w1⁺.

## How to run

Open [`Practical2_Backpropagation.ipynb`](Practical2_Backpropagation.ipynb) and Run All. No download is required.

Libraries: Python, NumPy.

## Notes and limitations

- Biases are held fixed, matching the article, so the derivation does not update bias terms.
- The notebook's 10,000-iteration check does not match the article in every digit. The article prints 0.0000351085. The closer of the two printed runs is 0.0000351019 (the other is 0.0000350848). The notebook reports that gap as unresolved; it sits in the 5th significant digit. The one-step derivation above is the result this folder claims.
