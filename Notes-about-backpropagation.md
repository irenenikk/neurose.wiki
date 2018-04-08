## Notes about backpropagation

The basic concept of backpropagation seems rather simple: We want to find the derivative of the loss function with respect to a certain weight `w_i`. This shows us how much that weight affects the loss or error of the network. The value of the derivative at the weight `w_i` gives us the *gradient* `d_i`. We then use that gradient to update each weight `w_i`with the following formula:

![Formula for updating weight](https://github.com/irenenikk/neurose/blob/master/docs/pics/updating_weights.png)

It's noteworthy that we want to move to the opposite direction of the gradient. Imagine the curve of the loss function. At any given point one can draw a tangent line, which shows the direction of the loss function at that point. The slope of the tangent line is the value of the function's derivative at that piont, which also describes change in the function. Since we're looking to minimize the function, we should move to the opposite direction of the gradient.

For example consider the following figure:

![Derivative of the loss function](https://github.com/irenenikk/neurose/blob/master/docs/pics/derivative.png)

The value of the derivative at point `w_i` is going to be a negative number, since the curve is descending there. At that point, the local minimum we want to reach is to our right, and so we want to take a step to the right i.e. the positive direction. If the derivative were to be positive, and the loss function rising, we want to go to the left to minimize the loss function.

So we need backpropagation to define `d_i` for each weight `w_i`, which means derivating a bunch. That's all fine and dandy and surprisingly intuitive, but how is it implemented?

The answer is rather mathematical. Basically we use [the chain rule](https://en.wikipedia.org/wiki/Chain_rule) to divide the derivative into pieces we know.

// TO BE COMPLETED
