"""Day 1 • Run with python3 day1_tokens.py. Add --quiz to test yourself."""

import sys
import numpy as np

# 1. Each word and punctuation mark is one token in this small vocabulary.
objects = ["violin", "painting", "vase", "sculpture"]
colors = ["red", "blue", "green", "gold"]
sentences = [
    f"{obj} is {color} . what color is {obj} ? {color} ."
    for obj in objects
    for color in colors
]
rows = [sentence.split() for sentence in sentences]
vocab = sorted({word for row in rows for word in row})
token_id = {word: i for i, word in enumerate(vocab)}
ids = np.array([[token_id[word] for word in row] for row in rows])

# 2. Reserve four combinations. The other twelve form one training batch.
held_out = [0, 5, 10, 15]
train = np.delete(ids, held_out, axis=0)


# 3. Each position predicts the next token. Try changing the second slice.
def batch(data):
    x = data[:, :-1]  # all rows, leave out the final token
    y = data[:, 1:]  # all rows, leave out the first token

    return x, y


x, y = batch(train)


def decode(sequence):
    return " ".join(vocab[i] for i in sequence)


def quiz(question, answer, hint):
    while input(question + " > ").strip().lower() != str(answer):
        print(hint)
    print("Correct.")


if __name__ == "__main__":
    print("Vocabulary", token_id)
    print("First training sentence:", decode(train[0]))
    print("x:", x[0], " shape:", x.shape)
    print("y:", y[0], " shape:", y.shape)
    assert x.shape == y.shape == (12, 10), "Each 11-token row creates 10 predictions."
    assert np.array_equal(x[:, 1:], y[:, :-1]), "Targets must be shifted one token."
    assert np.array_equal(y[:, -1], train[:, -1]), "Check the last target."
    if "--quiz" in sys.argv:
        quiz(
            "At index 1, the visible prefix is 'violin is'. What is the target word?",
            vocab[y[0, 1]],
            "Look at the third word of the sentence.",
        )
        quiz(
            "Which input index contains '?' (count from zero)?",
            list(x[0]).index(token_id["?"]),
            "Find the ID of '?' in x.",
        )
        quiz(
            "How many next-token predictions are scored in this batch?",
            y.size,
            "Multiply the number of rows by the number of positions.",
        )
    print("\n t   visible prefix                            target")
    for t in range(x.shape[1]):
        print(f"{t:2}   {decode(x[0, :t+1]):<40}  →  {vocab[y[0,t]]}")
    print("\nTry changing blue to gold in the first training example by swapping")
    print("the order of blue and gold in colors. Predict which x and y indices change.")
