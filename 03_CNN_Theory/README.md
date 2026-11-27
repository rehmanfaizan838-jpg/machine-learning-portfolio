# CNN Theory: Convolution, Size, Parameters and Receptive Field

Building blocks of a convolutional network, exam-style hand calculations, and a short review of LeNet, AlexNet, VGG, Inception and ResNet, closed by a small code demo.

Notebook: [`Practical3_CNN_Theory.ipynb`](Practical3_CNN_Theory.ipynb) (executed). No external dataset.

## Objective

Calculate convolution outputs, pooling outputs, feature-map sizes, parameter counts and receptive fields by hand, then check those calculations and a tiny trained CNN in code.

## Dataset

The worked problems use arrays written in the notebook. There is no external image dataset.

The closing demo trains on `sklearn.datasets.load_digits` (8×8 grayscale digits shipped with scikit-learn). The split is stratified, `test_size=0.3`, `random_state=42`.

## Method

- Output size: O = ⌊(W − F + 2P)/S⌋ + 1.
- Convolution parameters: (F·F·C_in + 1)·K.
- Receptive-field recurrence, as written in the notebook.
- Worked sizes include LeNet-5 C1, AlexNet conv1, a VGG 3×3 "same" layer, and ResNet conv1.
- The demo is a small PyTorch CNN trained for 30 epochs (`torch.manual_seed(0)`). Its parameter count is printed layer by layer.

## Results

From the executed notebook:

- 4×4 input convolved with a 3×3 vertical-edge kernel (S=1, P=0): **Y = [[0, 0], [−1, −4]]**.
- 2×2 max pooling of the notebook's example map: **[[6, 5], [3, 7]]**. Average pooling: **[[3.5, 2.0], [1.5, 3.5]]**.
- Output sizes: LeNet-5 C1 **28×28×6**; AlexNet conv1 **55×55×96**; VGG 3×3 "same" keeps **224**; ResNet conv1 **112**; 2×2 max pool (S=2) on 28×28 gives **14**.
- Demo network: **1,898** parameters. Printed test accuracy after 30 epochs: **0.9741**.

## How to run

Open [`Practical3_CNN_Theory.ipynb`](Practical3_CNN_Theory.ipynb) and Run All. No download is required. The demo imports PyTorch and scikit-learn.

Libraries: Python, NumPy, matplotlib, scikit-learn, PyTorch.

## Notes and limitations

- This folder is a calculation exercise. The architecture notes (LeNet, AlexNet, VGG, Inception, ResNet) are reviews, not re-implementations of those models.
- The 0.9741 figure is one 30-epoch run on a toy 8×8 digit set with a single stratified split. It is not a vision benchmark.
