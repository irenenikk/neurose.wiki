# About convolutional neural networks

Note that this is techincal documentation used to aid implementation, testing and make the behaviour of my layer implementations logical.

Sources:

[This Standford course material](http://cs231n.github.io/convolutional-networks/)

[This blog post](https://blog.algorithmia.com/convolutional-neural-nets-in-pytorch/)

[Pytorch documentation](https://pytorch.org/docs/stable/nn.html)

## Convolutional layer

Compute local correlations from imput using a fixed amount of filters. Includes learnable weights and biases.

## Parameter sharing

In order to reduce the amount of parameters used, the same weights of the filter are used on the same column, or depth slice, of the image:


With a filter of size `5x5`, and a stride of 2, the feature map of the first weight and bias would be calculated with:
```
V[0,0,0] = np.sum(X[:5,:5,:] * W0) + b0
V[1,0,0] = np.sum(X[2:7,:5,:] * W0) + b0
V[2,0,0] = np.sum(X[4:9,:5,:] * W0) + b0
V[3,0,0] = np.sum(X[6:11,:5,:] * W0) + b0
.
.
.
```

Each filter has different weights, which construct the third dimension of the output volume.

```
V[0,0,1] = np.sum(X[:5,:5,:] * W1) + b1
V[1,0,1] = np.sum(X[2:7,:5,:] * W1) + b1
V[2,0,1] = np.sum(X[4:9,:5,:] * W1) + b1
V[3,0,1] = np.sum(X[6:11,:5,:] * W1) + b1
.
.
.
V[0,1,1] = np.sum(X[:5,2:7,:] * W1) + b1 (example of going along y)
V[2,3,1] = np.sum(X[4:9,6:11,:] * W1) + b1 (or along both)
```

The weights of the filter are multiplied with a block of the input in an elementwise manner, and summed to one single number. The resulting numbers of all the dimensions of the input, calculated using the same weight tensor  (= parameter sharing), are summed together, and the bias is added lastly. Thus the filter weight vector must have the same third dimension as the input (usually three). The amount of distinct 

## The stride

The stride defines how a filter is moved along the input image. Most popular values are 1 and 2. The value can't be arbitrary, as the filters have to actually fit the whole image. If (input size - amount of neurons on conv layer + 2*zero padding)/stride + 1 is not an integer, the stride is impossible.

## Zero padding

Adds zero valued cells to both sides of the input. Allows controlling the size of the output of the layer. When stride is 1, in order to keep the size of the output the same as the input, set padding to be (amount of neurons in conv layer - 1)/2.

## Pooling layer

Reduce the amount of information passed on to the next layer.

