import numpy as np

def split_data(X, Y, proportions, rng = None):
    """Split input and output into 3 subsets for ML model.

    Arguments
    =========
    X, Y:        ndarrays where rows are number of observations
                    (both arrays have identical number of rows)
    proportions: list with decimal fraction of original data defining
                 allocation into three parts (train, validate, test sets,
                 respectively). The list is len(proportions)=3, and
                 contains floats that should sum to 1.0.
    rng:         numpy random generator instance for reproducibility. If None,
                 a new generator is created without a fixed seed.

    Returns
    =======
    X_train, X_val, X_test, Y_train, Y_val, Y_test:
     6 ndarrays (3 splits each for input and output), where the number of
     columns corresponds to the original input and output (respectively)
     and the sum of the number of rows is equal to the rows of the original
     input/output.
    """
    assert len(proportions) == 3, "Three proportions must be provided"
    assert abs(sum(proportions) - 1.0) < 1e-9, "Sum of proportions should be one"
    assert len(X) == len(Y), " and Y arrays must have same dimensions"

    # Shuffle data using random permutation of indices 
    if rng is None:
        rng = np.random.default_rng()
    indices = rng.permutation(len(X))

    # Create shuffled training, validation and test sets
    X_shuffled = X[indices]
    Y_shuffled = Y[indices]

    n_train = round(proportions[0] * len(X))
    n_val = round(proportions[1] * len(X))

    X_train = X_shuffled[:n_train]
    X_val = X_shuffled[n_train:n_train + n_val]
    X_test = X_shuffled[n_train + n_val:]

    Y_train = Y_shuffled[:n_train]
    Y_val = Y_shuffled[n_train:n_train + n_val]
    Y_test = Y_shuffled[n_train + n_val:]

    assert len(X_train) + len(X_val) + len(X_test) == len(X), "Generated datasets don't have same accumulated length as original"
    return X_train, X_val, X_test, Y_train, Y_val, Y_test