# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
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
    from math import lgamma, pi, sqrt, exp

    return exp, lgamma, mo, np, pi, plt, sqrt


@app.cell
def _(mo):
    mo.md(r"""
    # Statistical mechanics of money

    An interactive tour of the ideas in Drăgulescu & Yakovenko,
    *Statistical Mechanics of Money* (EPJ B, 2000), and the follow-ups by
    Chakraborti & Chakrabarti (saving propensity) and Yakovenko (debt, and the
    power-law tail of high earners).

    **The analogy:** agents are gas molecules, money is energy, and a trade is a
    collision that moves money between two agents while the pair total stays fixed.

    | Physics | Economy |
    |---|---|
    | molecule | agent |
    | energy $\varepsilon$ | money $m$ |
    | collision | pairwise trade |
    | energy conservation | money conservation |
    | temperature $T$ | average money per agent $\langle m \rangle$ |
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. The exchange model

    Each sweep, agents are randomly paired. For a pair $(i, j)$ with a saving
    propensity $\lambda$ (the fraction each agent holds back):

    $$m_i' = \lambda m_i + \epsilon (1-\lambda)(m_i + m_j), \qquad
      m_j' = \lambda m_j + (1-\epsilon)(1-\lambda)(m_i + m_j)$$

    where $\epsilon \sim U(0,1)$. The pair total $m_i + m_j$ never changes.

    **Predictions**

    - $\lambda = 0$: Boltzmann-Gibbs, $P(m) = \frac{1}{T} e^{-m/T}$ with $T = \langle m \rangle$.
    - $\lambda > 0$: a gamma distribution with shape $n = \frac{1+2\lambda}{1-\lambda}$,
      which develops a peak away from zero.
    - **Debt limit $m_d$:** agents may go down to $-m_d$. The exponential just shifts, so
      $P(m) \propto e^{-(m+m_d)/T}$ for $m \ge -m_d$, with $T = \langle m \rangle + m_d$.
      Debt acts like a negative-energy floor.

    Start everyone with the same money and watch the system relax. Try $\lambda=0$ first.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ### Measuring inequality: the Gini coefficient

    The plots below track inequality with the **Gini coefficient** $G$, which is 0 when
    everyone has the same amount and approaches 1 when one agent holds everything.

    **Definition:** half the mean absolute difference between two randomly chosen
    agents, relative to the mean $\mu$:

    $$G = \frac{1}{2 N^2 \mu} \sum_{i=1}^{N} \sum_{j=1}^{N} |m_i - m_j|$$

    **Sorted form** (what the code uses): rank the agents so that
    $m_{(1)} \le m_{(2)} \le \dots \le m_{(N)}$, then

    $$G = \frac{2 \sum_{i=1}^{N} i \, m_{(i)}}{N \sum_{i=1}^{N} m_{(i)}} - \frac{N+1}{N}$$

    **Lorenz-curve form:** if $L(p)$ is the share of total money held by the poorest
    fraction $p$ of agents, then

    $$G = 1 - 2\int_0^1 L(p)\,dp$$

    which is twice the area between the Lorenz curve and the line of perfect equality.

    **Equilibrium values** for the distributions above:

    - Boltzmann-Gibbs (exponential): $G = \tfrac{1}{2}$, independent of $T$.
    - Gamma with shape $n$: $G = \dfrac{\Gamma\!\left(n + \tfrac12\right)}{\sqrt{\pi}\,\Gamma(n+1)}$,
      with $n = \frac{1+2\lambda}{1-\lambda}$. At $n=1$ this recovers $\tfrac12$, and it falls
      as saving propensity $\lambda$ grows.

    $G$ is scale-invariant, so it doesn't depend on $T$. The notebook computes it on
    $m + m_d$ (money shifted so the floor is zero), because $G$ isn't meaningful for
    negative holdings.
    """)


@app.cell
def _(exp, lgamma, np, pi, sqrt):
    M0 = 100.0

    def gini(v):
        s = np.sort(v)
        n = len(s)
        return 2 * np.sum(np.arange(1, n + 1) * s) / (n * s.sum()) - (n + 1) / n

    def shape_n(lam):
        return (1 + 2 * lam) / (1 - lam)

    def gini_theory(lam):
        n = shape_n(lam)
        return exp(lgamma(n + 0.5) - lgamma(n + 1)) / sqrt(pi)

    def gamma_pdf(m, m0, lam, debt):
        n = shape_n(lam)
        temp = m0 + debt
        x = np.asarray(m, dtype=float) + debt
        out = np.zeros_like(x)
        ok = x > 0
        out[ok] = np.exp(
            n * np.log(n / temp) + (n - 1) * np.log(x[ok]) - n * x[ok] / temp - lgamma(n)
        )
        return out

    def tail_theory(m0, lam, debt, m_max, k=4000):
        """Theoretical P(M >= m) on a grid, by summing the density from the right end."""
        temp = m0 + debt
        hi = max(m_max * 1.2, 15 * temp - debt)
        grid = np.linspace(-debt, hi, k)
        pdf = gamma_pdf(grid, m0, lam, debt)
        dx = grid[1] - grid[0]
        ccdf = np.cumsum(pdf[::-1])[::-1] * dx - 0.5 * pdf * dx
        return grid, ccdf

    def simulate(n_agents, sweeps, m0, lam, debt, seed=1):
        rng = np.random.default_rng(seed)
        # shifted money x = m + debt >= 0 implements the debt floor m >= -debt
        x = np.full(n_agents, m0 + debt, dtype=float)
        half = n_agents // 2
        hist = [gini(x)]
        for _ in range(sweeps):
            perm = rng.permutation(n_agents)
            i, j = perm[:half], perm[half : 2 * half]
            pot = x[i] + x[j]
            eps = rng.random(half)
            xi = lam * x[i] + eps * (1 - lam) * pot
            xj = lam * x[j] + (1 - eps) * (1 - lam) * pot
            x[i] = xi
            x[j] = xj
            hist.append(gini(x))
        return x - debt, np.array(hist)

    return M0, gamma_pdf, gini_theory, simulate, tail_theory


@app.cell
def _(mo):
    lam = mo.ui.slider(0.0, 0.9, step=0.05, value=0.0, label="saving propensity λ")
    debt = mo.ui.slider(0, 200, step=10, value=0, label="debt limit m_d")
    sweeps = mo.ui.slider(1, 300, step=1, value=150, label="sweeps (trades per agent ≈ sweeps)")
    n_agents = mo.ui.slider(
        steps=[20, 50, 100, 200, 500, 1000, 2000, 5000],
        value=5000,
        label="number of agents N",
    )
    mo.hstack([lam, debt, sweeps, n_agents], justify="start", gap=2, wrap=True)
    return debt, lam, n_agents, sweeps


@app.cell
def _(M0, debt, lam, n_agents, simulate, sweeps):
    money, gini_hist = simulate(n_agents.value, sweeps.value, M0, lam.value, debt.value)
    return gini_hist, money


@app.cell
def _(M0, debt, gamma_pdf, gini_hist, gini_theory, lam, money, np, plt):
    _grid = np.linspace(-debt.value, max(money.max() * 1.05, 1.0), 600)
    _pdf = gamma_pdf(_grid, M0, lam.value, debt.value)
    _h, _e = np.histogram(money, bins=60, density=True)
    _c = 0.5 * (_e[1:] + _e[:-1])
    _keep = _h > 0

    fig, _ax = plt.subplots(1, 3, figsize=(14, 3.8))

    _ax[0].hist(money, bins=60, density=True, alpha=0.5, label="simulation")
    _ax[0].plot(_grid, _pdf, "r", lw=2, label="theory")
    _ax[0].set_xlabel("money m")
    _ax[0].set_ylabel("P(m)")
    _ax[0].set_title("Distribution of money")
    _ax[0].legend()

    _ax[1].semilogy(_c[_keep], _h[_keep], "o", ms=3, label="simulation")
    _ax[1].semilogy(_grid[_pdf > 0], _pdf[_pdf > 0], "r", lw=2, label="theory")
    _ax[1].set_xlabel("money m")
    _ax[1].set_title("Log scale: straight line = Boltzmann-Gibbs")
    _ax[1].legend()

    _ax[2].plot(gini_hist, label="simulation")
    _ax[2].axhline(gini_theory(lam.value), color="r", ls="--", label="equilibrium")
    _ax[2].set_xlabel("sweep")
    _ax[2].set_ylabel("Gini (of m + m_d)")
    _ax[2].set_title("Relaxation from equal wealth")
    _ax[2].legend()

    fig.tight_layout()
    fig


@app.cell
def _(M0, debt, lam, mo, money, np, plt, tail_theory):
    _n = len(money)
    _s = np.sort(money)
    _emp = np.arange(_n, 0, -1) / _n  # fraction of agents with money >= m_(i)

    _grid, _theory = tail_theory(M0, lam.value, debt.value, money.max())

    fig_ccdf, _ax = plt.subplots(figsize=(6.5, 3.8))
    _ax.semilogy(_s, _emp, lw=2, label="simulation")
    _ax.semilogy(_grid[_theory > 0], _theory[_theory > 0], "r--", lw=2, label="theory")
    _ax.axhline(1 / _n, color="gray", ls=":", label="1/N (a single agent)")
    _ax.set_xlim(-debt.value, money.max() * 1.05)
    _ax.set_ylim(0.5 / _n, 1.5)
    _ax.set_xlabel("money m")
    _ax.set_ylabel("P(M ≥ m)")
    _ax.set_title("Cumulative (tail) distribution")
    _ax.legend()
    fig_ccdf.tight_layout()

    mo.vstack(
        [
            mo.md(
                r"""
    **Cumulative view.** The fraction of agents with at least $m$, $P(M \ge m)$, has no
    empty-bin problem, because every agent contributes. For Boltzmann-Gibbs it is again
    exponential, $P(M \ge m) = e^{-(m+m_d)/T}$, a straight line on this log axis.
    The simulation can only resolve down to $1/N$, where a single agent is left.
    """
            ),
            fig_ccdf,
        ]
    )


@app.cell
def _(M0, debt, gamma_pdf, lam, mo, money, np, plt, tail_theory):
    _n = len(money)
    _rich_first = np.sort(money)[::-1]
    _rank = np.arange(1, _n + 1)

    # theory: the money m at rank r solves P(M >= m) = (r - 1/2) / N
    _grid, _ccdf = tail_theory(M0, lam.value, debt.value, money.max())
    _expected = np.interp((_rank - 0.5) / _n, _ccdf[::-1], _grid[::-1])

    # simulation: smallest number of richest agents whose money adds up to half the total
    _cum = np.cumsum(_rich_first)
    _half_rank = int(np.argmax(_cum >= 0.5 * _cum[-1]) + 1)

    # theory: richest fraction p whose share of all money, the integral of m*P(m) above
    # the cutoff, reaches 1/2
    _pdf = gamma_pdf(_grid, M0, lam.value, debt.value)
    _dx = _grid[1] - _grid[0]
    _held_above = np.cumsum((_grid * _pdf)[::-1])[::-1] * _dx
    _cut = np.where(_held_above >= 0.5 * (_grid * _pdf).sum() * _dx)[0].max()
    _half_theory = _ccdf[_cut] * _n

    fig_rank, _ax = plt.subplots(figsize=(6.5, 3.8))
    _ax.plot(
        _rank,
        _rich_first,
        "o",
        ms=2.5 if _n > 1000 else 5,
        label=f"each agent (N = {_n})",
    )
    _ax.plot(_rank, _expected, "r--", lw=2, label="theory")
    _ax.axvline(
        _half_rank,
        color="green",
        lw=1.5,
        label=f"richest {_half_rank} ({_half_rank / _n:.1%}) hold half of all money",
    )
    _ax.axvline(
        _half_theory,
        color="green",
        ls=":",
        lw=1.5,
        label=f"theory: {_half_theory / _n:.1%}",
    )
    _ax.axhline(0, color="gray", lw=0.6)
    _ax.set_xlabel("rank (1 = richest)")
    _ax.set_ylabel("money m")
    _ax.set_title("Every agent, richest first")
    _ax.legend()
    fig_rank.tight_layout()

    mo.vstack(
        [
            mo.md(
                r"""
    **One dot per agent.** Each dot is a single agent, sorted from richest to poorest. Use
    the *number of agents* slider to make the dots countable. For Boltzmann-Gibbs the
    curve is a logarithm, $m(r) = T \ln(N / r) - m_d$: a few agents far above the rest,
    then a long, slowly falling plateau of agents with modest holdings.

    **Half the money.** The green line marks how many of the richest agents it takes to hold
    half of all money. For the pure exponential, the richest fraction $p$ holds a share
    $p(1 - \ln p)$, and setting that to $\tfrac12$ gives $p \approx 18.7\%$. So random
    exchange alone concentrates half the wealth in under a fifth of the agents.
    """
            ),
            fig_rank,
        ]
    )


@app.cell
def _(
    M0,
    debt,
    gamma_pdf,
    gini_hist,
    gini_theory,
    lam,
    mo,
    money,
    n_agents,
    np,
):
    _temp = M0 + debt.value
    _n_agents = n_agents.value

    # "No money" = at most 1% of the average starting money; "in debt" = below zero.
    _broke_thr = 0.01 * M0
    _n_broke = int((money <= _broke_thr).sum())
    _n_debt = int((money < 0).sum())

    def _mass(_a, _b, _k=20000):
        # theoretical probability of the interval [a, b], midpoint rule on the density
        _x = _a + (np.arange(_k) + 0.5) * (_b - _a) / _k
        return float(gamma_pdf(_x, M0, lam.value, debt.value).sum() * (_b - _a) / _k)

    _p_broke = _mass(-debt.value, _broke_thr)
    _p_debt = _mass(-debt.value, 0.0) if debt.value > 0 else 0.0
    _cnt, _edges = np.histogram(money, bins=40)
    _cen = 0.5 * (_edges[1:] + _edges[:-1])
    _ok = _cnt >= 30
    if lam.value > 0:
        _fit = "n/a (not exponential when λ > 0)"
    elif _ok.sum() > 3:
        _slope = np.polyfit(_cen[_ok], np.log(_cnt[_ok]), 1)[0]
        _fit = f"{-1 / _slope:.1f}"
    else:
        _fit = "n/a (too few agents for a log-slope fit)"

    mo.md(f"""
    **Checks**

    - Money per agent: {money.mean():.2f} (started at {M0:.0f}, conserved)
    - Smallest holding: {money.min():.1f} (floor is {-debt.value})
    - Effective temperature, theory $T = \\langle m \\rangle + m_d$: {_temp:.1f}
    - Temperature fitted from the log-slope: {_fit}
    - Gini now: {gini_hist[-1]:.3f}, equilibrium theory: {gini_theory(lam.value):.3f}
      (0.5 for the pure exponential)
    - Agents with essentially no money (m ≤ {_broke_thr:.0f}, 1% of the average):
      **{_n_broke} of {_n_agents}** ({_n_broke / _n_agents:.2%}), theory {_p_broke:.2%}
    - Agents in debt (m < 0): **{_n_debt}** ({_n_debt / _n_agents:.1%}), theory {_p_debt:.1%}
    - Agents: {_n_agents}
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ### What to notice

    - **λ = 0, m_d = 0:** the log plot is a straight line, with slope $-1/T$. Inequality
      climbs to a Gini of 0.5 purely from random trading, with no skill or advantage.
    - **Raise λ:** thrift squeezes the distribution toward the mean; the peak appears and
      the Gini falls.
    - **Raise m_d:** the distribution shifts left, down to $-m_d$, and gets wider because
      $T = \langle m \rangle + m_d$. Total money is still conserved, since each debt is a
      matching credit. This is the closest thing here to a bond: lending creates a
      negative-energy state on one side and a positive claim on the other.

    ## 2. The superthermal tail

    Real income data are exponential for roughly the bottom 95%, but the top few percent
    follow a power law. Yakovenko's explanation: high earners grow mainly through
    *multiplicative* processes like investment returns, not by conserved exchange.

    A minimal model of that is a Kesten-type process,
    $w \to a\,w + 1$ with random $a = e^{\mu + \sigma z}$ and $\mu < 0$. Its stationary
    tail is a power law $P(w > x) \sim x^{-\alpha}$ with $\alpha = -2\mu/\sigma^2$.
    Here $\mu = -0.04$ and you can vary the volatility.
    """)


@app.cell
def _(mo):
    sigma = mo.ui.slider(0.15, 0.35, step=0.01, value=0.20, label="return volatility σ")
    sigma
    return (sigma,)


@app.cell
def _(np, plt, sigma):
    _mu = -0.04
    _rng = np.random.default_rng(7)
    _w = np.ones(20000)
    for _t in range(1500):
        _w = np.exp(_mu + sigma.value * _rng.standard_normal(_w.size)) * _w + 1.0

    _alpha_th = -2 * _mu / sigma.value**2
    _s = np.sort(_w)[::-1]
    _k = 400  # top 2%
    _alpha_hat = 1 / np.mean(np.log(_s[:_k] / _s[_k]))
    _ccdf = np.arange(1, _s.size + 1) / _s.size

    fig2, _ax = plt.subplots(1, 2, figsize=(11, 3.8))

    _ax[0].semilogy(_s, _ccdf, lw=1.5)
    _ax[0].set_xlabel("wealth w")
    _ax[0].set_ylabel("P(W > w)")
    _ax[0].set_title("Semilog: curves upward, not exponential")

    _ax[1].loglog(_s, _ccdf, lw=1.5, label="simulation")
    _ref_x = _s[_k] * np.array([1, _s[0] / _s[_k]])
    _ref_y = _ccdf[_k] * (_ref_x / _s[_k]) ** (-_alpha_th)
    _ax[1].loglog(_ref_x, _ref_y, "r--", label=f"slope -α = -{_alpha_th:.2f}")
    _ax[1].set_xlabel("wealth w")
    _ax[1].set_title(f"Log-log: power law (theory α = {_alpha_th:.2f}, Hill α̂ = {_alpha_hat:.2f})")
    _ax[1].legend()

    fig2.tight_layout()
    fig2


@app.cell
def _(mo):
    mo.md(r"""
    ## Summary

    1. Conserved pairwise exchange gives Boltzmann-Gibbs, with $T = \langle m \rangle$.
       Inequality emerges with no built-in advantage.
    2. Saving propensity turns it into a gamma distribution.
    3. Debt lowers the floor from 0 to $-m_d$ and raises the effective temperature.
    4. The bulk is "thermal"; the top tail is "superthermal", driven by multiplicative
       growth rather than exchange.

    **Relevance to the bond/equity question:** only the conserved-money part of this is
    literal thermodynamics. Interest, credit creation and returns break the conservation
    law, which is why the tail needs a different mechanism.

    **Papers:** Drăgulescu & Yakovenko, *Statistical mechanics of money*,
    [cond-mat/0001432](https://arxiv.org/abs/cond-mat/0001432); the short survey
    *Statistical Mechanics of Money, Income, and Wealth*; and
    *Statistical mechanics of money, debt, and energy consumption*.
    """)


if __name__ == "__main__":
    app.run()
