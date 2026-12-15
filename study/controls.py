"""Same-input historical and neural controls. Not used to adjust the primary rule."""


import numpy as np


from task5_surv.core import Interaction


def tabular_five(train, test, o):
    def g(x):
        return np.column_stack(
            (
                (1 - x[:, 0]) * (1 - x[:, 1]),
                (1 - x[:, 0]) * x[:, 1],
                x[:, 0] * (1 - x[:, 1]),
                x[:, 0] * x[:, 1],
            )
        )

    gates = g(train)
    new = g(test)
    probs = {"task5_shannon": [], "task5_robust": []}
    for y, w in zip(o.y.T, o.w.T):
        model = Interaction.from_training(gates, y, w, (2, 2))
        fit = model.fit(gates, y, w, rho=0.1)
        probs["task5_shannon"].append(new @ model.refs[0].h)
        probs["task5_robust"].append(new @ fit.h)
    return {k: np.stack(v, axis=1) for k, v in probs.items()}
