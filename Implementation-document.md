### Time complexity analysis

Time complexity analysis isn't very interesting in neural networks, which are notoriously slow, as they require a lot of calculations for a large amount of data. 

The speed can be somewhat augmented by using matrices; however, in the naive case, they aren't that fast either:

```
        for row in range(len(matrix1)):
            for col in range(len(matrix2[0])):
                sum = 0
                # i is column depth
                for i in range(len(matrix1[row])):
                    a = matrix1[row][i]
                    b = matrix2[i][col]
                    sum += a*b
                result[row][col] = sum
        return result
```

We can see, that matrix multiplication is O(n³) in the naive case as the multiplication is done for every row of the 1. matrix, we must access every column of the 2. matrix, as well as each cell in the first matrix. The procedure can be theoretically improved with Strassen algoritm, which however rarely works significantly better in the real world. In reality, the optimization is done on hardware level using, fast languages and a cache.

Another linear alegbra procedure, which is often needed (and is sort the lackey of the matrix multiplication) is transposing, where a new matrix is created, where the columns of the old matrix are turned into rows in the new one. This procedure takes naively O(n²), but again, can be heavily optimized on hardware level.

In this project I decided to focus on the functionality of the network, and so far I have only implemented matrix multiplication (and half of the motivation was to refresh my memory on its functionality). I have used a mixture of python lists and numpy arrays in the code.

I use the following operations provided by numpy:
- Matrix multiplication
- Transposing
- Summing the elements on a specific row in a matrix
- Calculating the shape of a matrix
- Matrix addition/substraction
- Doing the operation e^x on each cell x on a matrix
- Calculating the Euclidean distance between vectors

## TODO

Compare run times with pytorch 