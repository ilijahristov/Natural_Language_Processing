import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(1)

food = [
    "spinach sauteed with garlic over rice",
    "chard stems and leaves are delicious",
    "ongchoi is delicious sauteed with garlic",
    "ongchoi leaves with salty sauces",
    "collard greens and other salty leafy greens",
    "spinach is superb over rice",
    "garlic sauteed with chard leaves",
    "ongchoi is superb over rice",
]
finance = [
    "banking crises and debt problems",
    "the bank gave a loan with high interest",
    "banking regulation and debt crises",
    "the bank raised interest on the loan",
    "government debt problems turning into banking crises",
    "europe needs unified banking regulation",
]
corpus = (food + finance) * 20

tokens = [s.split() for s in corpus]
vocab = sorted({w for s in tokens for w in s})
w2i = {w: i for i, w in enumerate(vocab)}
Vn, d, WINDOW, K, LR, EPOCHS = len(vocab), 2, 2, 4, 0.05, 30   # d = 2 so we can plot it

pairs = []
for s in tokens:
    ids = [w2i[w] for w in s]
    for t, c in enumerate(ids):
        for j in range(-WINDOW, WINDOW + 1):
            if j != 0 and 0 <= t + j < len(ids):
                pairs.append((c, ids[t + j]))
pairs = np.array(pairs)

counts = np.bincount(pairs[:, 0], minlength=Vn).astype(float)
noise = counts ** 0.75
noise /= noise.sum()

V = rng.normal(0, 0.1, (Vn, d))
U = rng.normal(0, 0.1, (Vn, d))

food_words = {w for s in food for w in s.split()} - {"and", "with", "are", "is", "other", "over"}
fin_words = {w for s in finance for w in s.split()} - {"and", "with", "the", "a", "on", "into", "high", "needs"}
food_words -= fin_words
fin_words -= food_words


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


SNAP = [0, 1, 3, 10, 30]
snaps = {}


def snapshot(ep):
    snaps[ep] = ((V + U) / 2).copy()


snapshot(0)
for epoch in range(1, EPOCHS + 1):
    rng.shuffle(pairs)
    for c, o in pairs:
        negs = rng.choice(Vn, K, p=noise)
        vc, uo, un = V[c].copy(), U[o].copy(), U[negs].copy()
        s_pos = sigmoid(uo @ vc)
        s_neg = sigmoid(un @ vc)
        V[c] -= LR * ((s_pos - 1) * uo + (s_neg[:, None] * un).sum(0))
        U[o] -= LR * (s_pos - 1) * vc
        np.add.at(U, negs, -LR * s_neg[:, None] * vc[None, :])
    if epoch in SNAP:
        snapshot(epoch)

fig, axes = plt.subplots(1, len(SNAP), figsize=(4.2 * len(SNAP), 4.4))
for ax, ep in zip(axes, SNAP):
    E = snaps[ep]
    lim = np.abs(E).max() * 1.25
    for w, i in w2i.items():
        col = "tab:green" if w in food_words else "tab:red" if w in fin_words else "lightgray"
        ax.scatter(*E[i], color=col, s=22, zorder=2)
        if col != "lightgray" or w in ("is", "the"):
            ax.annotate(w, E[i], fontsize=7, xytext=(2, 2), textcoords="offset points")
    ax.set_title("epoch %d" % ep)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.axhline(0, color="k", lw=0.3)
    ax.axvline(0, color="k", lw=0.3)
fig.suptitle("word2vec in 2D: green = food words, red = finance words")
fig.tight_layout()
fig.savefig("/tmp/claude-0/s/569689737794/scratchpad/word2vec_2d.png", dpi=130)
print("saved")
