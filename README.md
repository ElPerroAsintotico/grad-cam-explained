# What moves a Grad-CAM highlight?

Keep the feature maps fixed and change the class whose score you differentiate. The brightest region moves from the left to the right.

![Two Grad-CAM maps computed from the same synthetic features. Class zero peaks to the left and class one to the right.](classes.png)

## Run it

```sh
# Python 3.12, in a fresh virtual environment
python -m pip install -r requirements.txt
python gradcam.py
```

[gradcam.py](gradcam.py) builds two synthetic 6 × 12 activation maps. A small classifier averages each channel, then scores the two classes with weights `(0.7, 0.3)` and `(0.3, 0.7)`. PyTorch differentiates the selected score with respect to the maps.

## A gradient you can check by hand

Each channel has 72 positions. Global average pooling gives each position the same share of the score. For class 0, the derivatives are therefore `0.7/72` and `0.3/72` at every position.

Grad-CAM averages those gradients spatially, uses them to weight the activation maps and applies a ReLU. [The test](test_gradcam.py) compares the automatic result with the analytical expression before display normalisation.

The motivating question came from a lab on chest X-ray classifiers. This example demonstrates the calculation on synthetic activations. It makes no claim about trained ResNets or the location of disease.

Reference: [Selvaraju et al., Grad-CAM, ICCV 2017](https://arxiv.org/abs/1610.02391).
