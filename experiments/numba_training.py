"""Sparse forward pass and batched RMSprop for the 5x5 navigation task."""

import numpy as np
from numba import njit


TEAM, RANDOM, INFORMED = 0, 1, 2


@njit(inline="always")
def forward(x, w, b, v, c, h, q):
    # One-hot inputs let us sum only the active rows of the first layer.
    for j in range(len(b)):
        z = w[x[0], j]
        for i in range(1, len(x)):
            z += w[x[i], j]
        h[j] = max(z + b[j], np.float32(0))
    for a in range(4):
        z = np.float32(0)
        for j in range(len(b)):
            z += h[j] * v[j, a]
        q[a] = z + c[a]


@njit
def rms(p, g, ms, lr):
    """Apply uncentered RMSprop and clear the accumulated gradients."""
    rho, decay, eps = np.float32(0.9), np.float32(0.1), np.float32(1e-10)
    for i in range(p.size):
        ms.flat[i] = rho * ms.flat[i] + decay * g.flat[i] * g.flat[i]
        p.flat[i] -= lr * g.flat[i] / np.sqrt(ms.flat[i] + eps)
        g.flat[i] = 0


@njit(inline="always")
def accumulate(x, action, target, h, q, v, grads, scale):
    # Derivative of the mean squared error for the selected action.
    dw, db, dv, dc = grads
    delta = scale * (q[action] - target)
    dc[action] += delta
    for j in range(len(h)):
        if h[j] > 0:
            dv[j, action] += delta * h[j]
            u = delta * v[j, action]
            db[j] += u
            for k in x:
                dw[k, j] += u


@njit(nogil=True)
def simulate(
    steps,
    interval,
    lr,
    batch_size,
    gamma,
    es,
    er,
    mode,
    goals,
    moves,
    env_rng,
    sender_rngs,
    receiver_rng,
    senders,
    w,
    b,
    v,
    c,
):
    """Train in place and record completed episodes and successes per interval."""
    m, _, n = senders.shape
    lr = np.float32(lr)
    scale = np.float32(2 / batch_size)
    # Both Keras optimizers start with zero running averages of squared gradients.
    sg, sm = np.zeros_like(senders), np.zeros_like(senders)
    grads = (np.zeros_like(w), np.zeros_like(b), np.zeros_like(v), np.zeros_like(c))
    ms = (np.zeros_like(w), np.zeros_like(b), np.zeros_like(v), np.zeros_like(c))
    h, q = np.empty(len(b), np.float32), np.empty(4, np.float32)
    next_h, next_q = h.copy(), q.copy()
    x = np.empty(m + 1, np.int64)
    messages = np.empty(m, np.int64)
    counts = np.zeros((steps // interval, 2), np.int64)
    talk = True
    receiver_count = sender_count = pos = goal = 0

    for t in range(steps):
        if talk:
            # One communication step per episode. Messages stay fixed until reset.
            pos = 12
            goal = goals[env_rng.integers(0, len(goals))]
            for i in range(m):
                if mode == RANDOM:
                    symbol = sender_rngs[i].integers(0, n)
                elif mode == INFORMED:
                    symbol = goal
                elif sender_rngs[i].random() < es:
                    symbol = sender_rngs[i].integers(0, n)
                else:
                    symbol = np.argmax(senders[i, goal] + senders[i, 25])
                messages[i] = symbol
                x[i + 1] = 25 + i * n + symbol
            talk = False
            continue

        # The receiver sees its position and one active input per sender.
        x[0] = pos
        forward(x, w, b, v, c, h, q)
        action = receiver_rng.integers(0, 4) if receiver_rng.random() < er else np.argmax(q)
        new = moves[pos, action]
        win = new == goal
        talk = win or env_rng.random() < 1 - gamma

        # A terminal transition uses only its reward. Otherwise bootstrap from the next state.
        target = np.float32(win)
        if not talk:
            x[0] = new
            forward(x, w, b, v, c, next_h, next_q)
            target = np.float32(gamma) * np.max(next_q)
            x[0] = pos
        accumulate(x, action, target, h, q, v, grads, scale)
        pos = new
        receiver_count += 1
        if receiver_count == batch_size:
            rms(w, grads[0], ms[0], lr)
            rms(b, grads[1], ms[1], lr)
            rms(v, grads[2], ms[2], lr)
            rms(c, grads[3], ms[3], lr)
            receiver_count = 0

        if not talk:
            continue
        counts[t // interval, 0] += 1
        counts[t // interval, 1] += int(win)
        if mode != TEAM:
            continue

        # The same final reward trains every sender, once per completed episode.
        for i in range(m):
            a = messages[i]
            error = senders[i, goal, a] + senders[i, 25, a] - np.float32(win)
            sg[i, goal, a] += scale * error
            sg[i, 25, a] += scale * error
        sender_count += 1
        if sender_count == batch_size:
            rms(senders, sg, sm, lr)
            sender_count = 0
    return counts
