"""Show which sentences a hotel model gets to see, then compare its predictions."""

from .experiment import ARMS, ID, VOCAB, dataset, forward, run, softmax


def show(row):
    return " ".join(VOCAB[i] for i in row)


def main():
    for arm in ARMS:
        routes, tags, test = dataset(arm, 0)
        print("\n", arm.upper())
        print("Routing record:", show(routes[0]))
        if arm != "routing_only":
            for word in ("dirty", "grimy"):
                print("Staff tag:", show(next(r for r in tags if r[3] == ID[word])))
        else:
            print("No staff tags. Repeat the routing record.")
        example = next(r for r in test if r[3] == ID["grimy"] and r[1] == ID["bathtub"])
        print("Held-out question:", show(example[:-1]))
        print("    step   top prediction   P(housekeeping)   P(maintenance)")

        def observe(step, p):
            if step in (0, 150, 300, 400):
                prob = softmax(forward(p, example[None, :-1])[0][0, -1])
                print(
                    f"{step:8}   {VOCAB[prob.argmax()]:16} {prob[ID['housekeeping']]:.2%}             {prob[ID['maintenance']]:.2%}"
                )

        list(run(0, 0, arm, observe=observe))
    print(
        "\nOne example, seed 0, split A. Run python3 -m provenire.summary for aggregate results."
    )


if __name__ == "__main__":
    main()
