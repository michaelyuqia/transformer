"""Greedy completion with a saved checkpoint. Pass the object and color as arguments."""

import argparse
import numpy as np
import lab
from day1_tokens import objects, colors, token_id, decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object", choices=objects)
    parser.add_argument("color", choices=colors)
    args = parser.parse_args()
    try:
        with np.load("model.npz", allow_pickle=False) as checkpoint:
            for name, weight in lab.p.items():
                weight[:] = checkpoint[name]
    except FileNotFoundError:
        parser.error("Run python3 lab.py train first.")
    prefix = np.array([[token_id[w] for w in (args.object, "is", args.color)]])
    _, sequence = lab.decode(prefix, cached=True)
    print(decode(sequence[0]))


if __name__ == "__main__":
    main()
