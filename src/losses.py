import numpy as np


def svm_loss(scores, y, delta=1.0):

    N = scores.shape[0]

    correct_scores = scores[np.arange(N), y]

    margins = np.maximum(
        0,
        scores - correct_scores[:, np.newaxis] + delta
    )

    margins[np.arange(N), y] = 0

    loss = np.sum(margins) / N

    return loss


def cross_entropy_loss(scores, y):

    N = scores.shape[0]

    shifted_scores = scores - np.max(
        scores, axis=1, keepdims=True
    )

    exp_scores = np.exp(shifted_scores)

    log_sum_exp = np.log(
        np.sum(exp_scores, axis=1)
    )

    correct_scores = shifted_scores[np.arange(N), y]

    losses = log_sum_exp - correct_scores

    loss = np.mean(losses)

    return loss

if __name__ == "__main__":

    scores = np.array([
        [3.0, 1.0, 2.0],
        [1.0, 2.0, 3.0]
    ])

    y = np.array([0, 1])

    svm = svm_loss(scores, y)
    ce = cross_entropy_loss(scores, y)

    print(f"SVM Loss: {svm:.4f}")
    print(f"Cross-Entropy Loss: {ce:.4f}")

    assert np.isclose(svm, 1.0)
    assert np.isclose(ce, 0.9076059644)

    print("All tests passed!")