## Weekly report 1

### Hours used: 4

I started the project simply by orienting myself to the subject. I decided to use Python, which means that there are many useful resources available. I skimmed through [a tutorial](http://www.wildml.com/2015/09/implementing-a-neural-network-from-scratch/) about implementing a neural network in Python, which made me consider having tanh as one of the activation functions, event though I had never heard of it before. My original plan was to only implement relu and sigmoid.

At the moment I think the API should work the same way as in Pytorch: in order to use the model, one has to define the layers in a constructor, and the feedforward function. The module provides at least one loss function (either cross entropy or mean sqaure), and backpropagation is done when loss.backward() is called. If If I have time, I will implement a separate optimizer to ease updating the model's parameters in gradient descent. The module will provide a linear layer. A possible additional feature would be convolution, but I do not expect to have time to implement it.

I decided to start by implementing matrix multiplication, which will be needed in the feedforward function of the neural network. This also gave me the initiative to revise how the feedforward function is works. Next I will move to loss functions, and bacpropagation next, which I expect to be the hardest part.
