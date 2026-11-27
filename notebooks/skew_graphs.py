# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "matplotlib",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.linalg import expm

    return expm, mo, np, plt


@app.cell
def _(mo):
    mo.md(r"""
    # Skew-symmetric matrices and directed graphs

    Every square matrix splits uniquely into a symmetric and a skew-symmetric part:

    $$M = \underbrace{\tfrac12 (M + M^\top)}_{\text{symmetric}} + \underbrace{\tfrac12 (M - M^\top)}_{\text{skew}}$$

    For a directed graph with adjacency matrix $A$, the skew part $S = A - A^\top$
    keeps only the **net direction** of each connection.
    Entry $S_{ij}$ is $+1$ for $i \to j$, $-1$ for $j \to i$, and $0$ for neither
    (or for a mutual pair that cancels).

    This is the same split as the inner/outer product in geometric algebra: the symmetric part
    is the dot-like piece, the skew part is the wedge-like piece.
    """)


@app.cell
def _(mo):
    n_nodes = mo.ui.slider(3, 12, value=7, label="Nodes")
    density = mo.ui.slider(0.1, 0.9, step=0.05, value=0.35, label="Edge probability")
    seed = mo.ui.slider(0, 50, value=3, label="Random seed")
    mo.hstack([n_nodes, density, seed], justify="start")
    return density, n_nodes, seed


@app.cell
def _(density, n_nodes, np, seed):
    _rng = np.random.default_rng(seed.value)
    A = (_rng.random((n_nodes.value, n_nodes.value)) < density.value).astype(float)
    np.fill_diagonal(A, 0)
    S = A - A.T
    Sym = A + A.T
    return A, S, Sym


@app.cell
def _(A, S, Sym, np, plt):
    _fig, _axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for _ax, _M, _title in zip(
        _axes, [A, Sym, S], ["A (adjacency)", "A + Aᵀ (symmetric)", "S = A − Aᵀ (skew)"]
    ):
        _im = _ax.imshow(_M, cmap="RdBu", vmin=-2, vmax=2)
        _ax.set_title(_title)
        _ax.set_xticks(range(_M.shape[0]))
        _ax.set_yticks(range(_M.shape[0]))
    _fig.tight_layout()
    _fig.colorbar(_im, ax=_axes, shrink=0.8)
    _fig.suptitle(f"Skew check: max |S + Sᵀ| = {np.abs(S + S.T).max():.1f}", y=1.04)
    plt.gca()


@app.cell
def _(A, S, mo, np, plt):
    # Circular layout; draw net-direction edges from S
    _n = A.shape[0]
    _theta = np.linspace(0, 2 * np.pi, _n, endpoint=False)
    _pos = np.c_[np.cos(_theta), np.sin(_theta)]
    _fig2, _ax2 = plt.subplots(figsize=(4.5, 4.5))
    for _i in range(_n):
        for _j in range(_n):
            if S[_i, _j] > 0:
                _ax2.annotate(
                    "",
                    xy=_pos[_j],
                    xytext=_pos[_i],
                    arrowprops=dict(arrowstyle="->", color="tab:blue", shrinkA=10, shrinkB=10),
                )
    _ax2.scatter(_pos[:, 0], _pos[:, 1], s=250, color="white", edgecolor="k", zorder=3)
    for _i in range(_n):
        _ax2.text(*_pos[_i], str(_i), ha="center", va="center", zorder=4)
    _ax2.set_aspect("equal")
    _ax2.axis("off")
    _ax2.set_title("Net-direction graph encoded by S")
    mo.vstack([mo.md("## The graph encoded by S\nMutual edges cancel and disappear."), plt.gca()])


@app.cell
def _(mo):
    mo.md(r"""
    ## Spectrum: purely imaginary eigenvalues

    For real skew-symmetric $S$, every eigenvalue is purely imaginary and comes in
    conjugate pairs $\pm i\lambda$. Equivalently, $iS$ is Hermitian, which is why
    "Hermitian adjacency" spectral methods work for directed graphs.
    """)


@app.cell
def _(S, np, plt):
    _w = np.linalg.eigvals(S)
    _fig3, _ax3 = plt.subplots(figsize=(4.5, 3.2))
    _ax3.axhline(0, color="gray", lw=0.5)
    _ax3.axvline(0, color="gray", lw=0.5)
    _ax3.scatter(_w.real, _w.imag, color="tab:red")
    _ax3.set_xlabel("Re")
    _ax3.set_ylabel("Im")
    _ax3.set_xlim(-1, 1)
    _ax3.set_title(f"Eigenvalues of S (max |Re| = {np.abs(_w.real).max():.1e})")
    plt.gca()


@app.cell
def _(mo):
    mo.md(r"""
    ## From skew matrix to rotation

    Skew-symmetric matrices form the Lie algebra $\mathfrak{so}(n)$, so exponentiating one gives
    an orthogonal matrix. Two standard maps:

    - **Matrix exponential:** $W = \exp(S)$
    - **Cayley transform:** $W = (I + S)(I - S)^{-1}$

    Both give $W^\top W = I$ for *any* skew $S$. This is the basis of skew-symmetric
    parameterizations of orthogonal weights in recurrent networks. Here we scale the graph's
    $S$ by a factor $t$ and check orthogonality.
    """)


@app.cell
def _(mo):
    scale = mo.ui.slider(0.0, 1.5, step=0.05, value=0.4, label="Scale t")
    scale
    return (scale,)


@app.cell
def _(S, expm, np, scale):
    _St = scale.value * S
    _I = np.eye(S.shape[0])
    W_exp = expm(_St)
    W_cay = (_I + _St) @ np.linalg.inv(_I - _St)
    err_exp = np.abs(W_exp.T @ W_exp - _I).max()
    err_cay = np.abs(W_cay.T @ W_cay - _I).max()
    det_exp = np.linalg.det(W_exp)
    det_cay = np.linalg.det(W_cay)
    return det_cay, det_exp, err_cay, err_exp


@app.cell
def _(det_cay, det_exp, err_cay, err_exp, mo):
    mo.md(
        f"""
    | Map | max abs(WᵀW − I) | det W |
    |---|---|---|
    | exp(tS) | {err_exp:.2e} | {det_exp:.6f} |
    | Cayley | {err_cay:.2e} | {det_cay:.6f} |

    Both land at determinant +1 (a proper rotation), as expected.
    """
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 2D sanity check: one parameter, one rotation

    For $S = \begin{pmatrix} 0 & -\theta \\ \theta & 0 \end{pmatrix}$, $\exp(S)$ is exactly
    rotation by angle $\theta$. In $n$ dimensions the $n(n-1)/2$ independent entries of $S$
    play the role of rotation angles in each coordinate plane, the bivector picture.
    """)


@app.cell
def _(mo):
    theta = mo.ui.slider(0, 2 * 3.14159, step=0.05, value=1.0, label="θ")
    theta
    return (theta,)


@app.cell
def _(expm, np, plt, theta):
    _S2 = np.array([[0.0, -theta.value], [theta.value, 0.0]])
    _R = expm(_S2)
    _expected = np.array(
        [[np.cos(theta.value), -np.sin(theta.value)], [np.sin(theta.value), np.cos(theta.value)]]
    )
    _v = np.array([1.0, 0.0])
    _rv = _R @ _v
    _fig4, _ax4 = plt.subplots(figsize=(3.6, 3.6))
    _ax4.annotate("", xy=_v, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="gray"))
    _ax4.annotate("", xy=_rv, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="tab:blue"))
    _ax4.set_xlim(-1.2, 1.2)
    _ax4.set_ylim(-1.2, 1.2)
    _ax4.set_aspect("equal")
    _ax4.grid(alpha=0.3)
    _ax4.set_title(f"exp(S) matches rotation: {np.allclose(_R, _expected)}")
    plt.gca()


@app.cell
def _(mo):
    mo.md(r"""
    ## Caveats

    - `exp` and the Cayley transform reach only $\det = +1$ (no reflections).
    - Cayley cannot reach orthogonal matrices with an eigenvalue of $-1$.
    - Both cost $O(n^3)$, which hurts for large matrices.
    - Weighted graphs work the same way: $S = W - W^\top$ is the net flow from $i$ to $j$.
    """)


if __name__ == "__main__":
    app.run()
