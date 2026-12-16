# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "polars",
#     "altair",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import polars as pl
    import altair as alt

    alt.data_transformers.disable_max_rows()
    return alt, mo, np, pl


@app.cell
def _(mo):
    mo.md(r"""
    # Power as causal influence: building it one rung at a time

    This is the power-dynamics model from `power_dynamics.py`, rebuilt as a
    **ladder**. Rung 1 is the simplest model that shows anything. Each later
    rung adds *exactly one* mechanism, with its own slider, and shows what
    that addition changed by plotting the new run against the previous rung
    (the grey curve).

    | Rung | Adds | Question it answers |
    |---|---|---|
    | 1 | returns to power $\alpha$ | Can advantage compound on its own? |
    | 2 | random shocks $\sigma$ | Does luck change the outcome, or only the winner? |
    | 3 | checks $\kappa$ | Can accountability hold concentration back? |
    | 4 | capture $\gamma$ | Can the powerful switch the checks off? |
    | 5 | redistribution $\tau$ | Can a flat tax rescue a captured system? |

    Each rung keeps the sliders of the rungs above it, so changing an earlier
    slider reruns everything below. Total resources are held fixed, so only
    **relative** power matters. Below the ladder are the causal tools from the
    original notebook (the do-intervention and the phase map), run on the
    finished model.
    """)


@app.cell
def _(mo):
    n_actors = mo.ui.slider(5, 50, value=20, label="Actors N")
    steps = mo.ui.slider(50, 600, step=50, value=300, label="Time steps T")
    growth = mo.ui.slider(0.01, 0.2, step=0.01, value=0.05, label="Growth g")
    seed = mo.ui.number(0, 9999, value=0, label="Seed")
    mo.vstack(
        [
            mo.md(
                r"""
    ## The world (shared by every rung)

    $N$ actors, each holding resources $r_i(t)$. They start with a mild spread
    (log-normal, scale 0.3), so there is a little inequality for the dynamics
    to act on. Each step, new value worth a fraction $g$ of the total appears
    and is shared out. The **seed** fixes the starting resources and the random
    shocks, so every rung sees the same luck.
    """
            ),
            mo.hstack([n_actors, steps, growth, seed], justify="start"),
        ]
    )
    return growth, n_actors, seed, steps


@app.cell
def _(growth, n_actors, seed, steps):
    world = dict(
        N=n_actors.value,
        T=steps.value,
        growth=growth.value,
        seed=int(seed.value),
    )
    return (world,)


@app.cell
def _(alt, mo, np, pl):
    def simulate(N, T, alpha, growth, tau, kappa, gamma, sigma, seed, intervene=None):
        """Return resources array of shape (T+1, N).

        Every mechanism is switched off by its neutral value (sigma=0, kappa=0,
        tau=0), so one function serves every rung of the ladder.
        intervene = (t0, actor, delta) applies do(r_actor += delta) at step t0.
        Shocks are drawn up front so factual and counterfactual runs share them.
        """
        _rng = np.random.default_rng(seed)
        _r = _rng.lognormal(0.0, 0.3, N)
        _eps = _rng.normal(0.0, sigma, (T, N))
        _R = np.empty((T + 1, N))
        _R[0] = _r
        for _t in range(T):
            if intervene is not None and _t == intervene[0]:
                _r = _r.copy()
                _r[intervene[1]] += intervene[2]
            _total = _r.sum()
            _w = _r**alpha
            _share = _w / _w.sum()
            _gain = growth * _total * _share
            _excess = np.clip(_share - 1.0 / N, 0.0, None)
            _push = kappa * _excess * (1.0 - _share) ** gamma * _r
            _tax = tau * _r
            _pool = _push.sum() + _tax.sum()
            _r = _r + _gain - _push - _tax + _pool / N
            _r = _r * np.exp(_eps[_t] - sigma**2 / 2)
            _r = _r * _total / _r.sum()
            _R[_t + 1] = _r
        return _R

    def shares(R):
        return R / R.sum(axis=1, keepdims=True)

    def hhi_effective(R):
        """Effective number of actors, 1/HHI. Equals N when equal, 1 at monopoly."""
        _s = shares(R)
        return 1.0 / (_s**2).sum(axis=1)

    def verdict(n_eff, N):
        if n_eff < 2:
            return "**Runaway:** power has concentrated."
        if n_eff > 0.6 * N:
            return "**Damped:** power stays spread out."
        return "**In between:** partial concentration."

    def rung_view(R_new, R_prev, N, new_label, prev_label, title):
        """Two panels: each actor's share, and concentration with vs without this rung."""
        _s = shares(R_new)
        _share_df = pl.DataFrame(
            {
                "t": np.repeat(np.arange(_s.shape[0]), _s.shape[1]),
                "actor": np.tile(np.arange(_s.shape[1]), _s.shape[0]),
                "share": _s.ravel(),
            }
        )
        _lines = (
            alt.Chart(_share_df)
            .mark_line(strokeWidth=1, opacity=0.7)
            .encode(
                x=alt.X("t:Q", title="time"),
                y=alt.Y("share:Q", title="share of resources"),
                color=alt.Color("actor:N", legend=None),
                tooltip=["actor", "t", alt.Tooltip("share:Q", format=".3f")],
            )
            .properties(width=380, height=260, title=f"{title}: each actor's share")
        )
        _neff_new = hhi_effective(R_new)
        _neff_prev = hhi_effective(R_prev)
        _eff_df = pl.concat(
            [
                pl.DataFrame({"t": np.arange(len(_v)), "effective actors": _v, "run": _lbl})
                for _v, _lbl in [(_neff_prev, prev_label), (_neff_new, new_label)]
            ]
        )
        _eff = (
            alt.Chart(_eff_df)
            .mark_line()
            .encode(
                x=alt.X("t:Q", title="time"),
                y=alt.Y(
                    "effective actors:Q",
                    title="effective number of actors (1/HHI)",
                    scale=alt.Scale(domain=[0, N]),
                ),
                color=alt.Color(
                    "run:N",
                    title=None,
                    scale=alt.Scale(domain=[prev_label, new_label], range=["#9aa0a6", "#4c78a8"]),
                    legend=alt.Legend(orient="bottom", direction="vertical", labelLimit=380),
                ),
                tooltip=["run", "t", alt.Tooltip("effective actors:Q", format=".2f")],
            )
            .properties(width=380, height=260, title="Concentration: with vs without")
        )
        return mo.vstack(
            [
                mo.hstack([_lines, _eff]),
                mo.md(
                    f"{verdict(_neff_new[-1], N)} Final effective number of actors: "
                    f"**{_neff_new[-1]:.2f}** of {N}, against **{_neff_prev[-1]:.2f}** "
                    f"without this addition."
                ),
            ]
        )

    return hhi_effective, rung_view, shares, simulate, verdict


@app.cell
def _(mo):
    alpha = mo.ui.slider(0.6, 2.0, step=0.05, value=1.2, label="Returns to power α")
    mo.vstack(
        [
            mo.md(
                r"""
    ---
    ## Rung 1. Returns to power

    The simplest model that does anything. Each step, new value $gR$ is shared
    in proportion to each actor's **influence share**
    $$
    s_i = \frac{r_i^{\alpha}}{\sum_j r_j^{\alpha}}
    $$
    so $\tilde r_i = r_i + g R\, s_i$, and then everything is rescaled to keep
    the total fixed: $r_i(t+1) = R\,\tilde r_i / \sum_j \tilde r_j$.

    There is no noise, no pushback, no tax. At $\alpha = 1$, influence share
    equals resource share, growth is perfectly fair, and nothing moves. With
    $\alpha > 1$ power has *increasing returns*: being big makes you
    disproportionately bigger. With $\alpha < 1$ the big actors' influence lags
    their resources and the field levels out. The grey curve is the fair case
    $\alpha = 1$.
    """
            ),
            alpha,
        ]
    )
    return (alpha,)


@app.cell
def _(alpha, rung_view, simulate, world):
    _rest = dict(sigma=0.0, kappa=0.0, gamma=0.0, tau=0.0)
    r1_run = simulate(**world, alpha=alpha.value, **_rest)
    _fair = simulate(**world, alpha=1.0, **_rest)
    rung_view(
        r1_run,
        _fair,
        world["N"],
        new_label=f"rung 1: α = {alpha.value:g}",
        prev_label="α = 1 (fair growth)",
        title="Rung 1",
    )
    return (r1_run,)


@app.cell
def _(mo):
    sigma = mo.ui.slider(0.0, 0.3, step=0.01, value=0.05, label="Noise σ")
    mo.vstack(
        [
            mo.md(
                r"""
    ---
    ## Rung 2. Add luck

    After the gain, every actor takes a random, **mean-preserving** shock, with
    $\varepsilon_i \sim \mathcal N(0, \sigma^2)$:
    $$
    \hat r_i = \tilde r_i \, e^{\varepsilon_i - \sigma^2/2}
    $$
    and the rescaling now acts on $\hat r_i$. Nothing else changes. The
    question is whether luck changes *whether* power concentrates, or only
    *who* ends up on top. Compare the two curves, then change the seed in the
    world panel and watch the winner change.
    """
            ),
            sigma,
        ]
    )
    return (sigma,)


@app.cell
def _(alpha, r1_run, rung_view, sigma, simulate, world):
    r2_run = simulate(**world, alpha=alpha.value, sigma=sigma.value, kappa=0.0, gamma=0.0, tau=0.0)
    rung_view(
        r2_run,
        r1_run,
        world["N"],
        new_label=f"rung 2: + noise σ = {sigma.value:g}",
        prev_label="rung 1 (no noise)",
        title="Rung 2",
    )
    return (r2_run,)


@app.cell
def _(mo):
    kappa = mo.ui.slider(0.0, 1.5, step=0.05, value=0.15, label="Accountability κ")
    mo.vstack(
        [
            mo.md(
                r"""
    ---
    ## Rung 3. Add checks

    Everyone else pushes back on any actor holding more than an equal share.
    The excess over an equal share, and the pushback it triggers, are
    $$
    e_i = \max\!\left(s_i - \tfrac{1}{N},\ 0\right), \qquad
    P_i = \kappa \, e_i \, r_i
    $$
    and the pushback is pooled and **redistributed equally**:
    $$
    \tilde r_i = r_i + G_i - P_i + \frac{1}{N}\sum_j P_j,
    \qquad G_i = g R\, s_i
    $$
    $\kappa$ is accountability: how hard the system pushes back on dominance.
    Starting from the runaway of rung 1, how much does it take to hold power
    in place?
    """
            ),
            kappa,
        ]
    )
    return (kappa,)


@app.cell
def _(alpha, kappa, r2_run, rung_view, sigma, simulate, world):
    r3_run = simulate(
        **world, alpha=alpha.value, sigma=sigma.value, kappa=kappa.value, gamma=0.0, tau=0.0
    )
    rung_view(
        r3_run,
        r2_run,
        world["N"],
        new_label=f"rung 3: + checks κ = {kappa.value:g}",
        prev_label="rung 2 (no checks)",
        title="Rung 3",
    )
    return (r3_run,)


@app.cell
def _(mo):
    gamma = mo.ui.slider(0.0, 12.0, step=0.5, value=6.0, label="Capture γ")
    mo.vstack(
        [
            mo.md(
                r"""
    ---
    ## Rung 4. Add capture

    A dominant actor can weaken the checks *on itself*. Pushback is now scaled
    by $(1 - s_i)^{\gamma}$:
    $$
    P_i = \kappa \, e_i \, (1 - s_i)^{\gamma} \, r_i
    $$
    The bigger the actor's share $s_i$, the smaller its factor, so the
    powerful control their own parents in the graph. At $\gamma = 0$ the factor
    is 1 and this is rung 3 exactly. Accountability is "on paper" unchanged,
    but it stops working against the people it was meant for. (If you set
    $\kappa = 0$ in rung 3 there is nothing to capture, and this rung will show
    no change.)
    """
            ),
            gamma,
        ]
    )
    return (gamma,)


@app.cell
def _(alpha, gamma, kappa, r3_run, rung_view, sigma, simulate, world):
    r4_run = simulate(
        **world,
        alpha=alpha.value,
        sigma=sigma.value,
        kappa=kappa.value,
        gamma=gamma.value,
        tau=0.0,
    )
    rung_view(
        r4_run,
        r3_run,
        world["N"],
        new_label=f"rung 4: + capture γ = {gamma.value:g}",
        prev_label="rung 3 (no capture)",
        title="Rung 4",
    )
    return (r4_run,)


@app.cell
def _(mo):
    tau = mo.ui.slider(0.0, 0.1, step=0.005, value=0.02, label="Redistribution τ")
    mo.vstack(
        [
            mo.md(
                r"""
    ---
    ## Rung 5. Add redistribution

    A flat rate $\tau$ is taken from every actor in proportion to what it
    holds, pooled with the pushback, and shared equally:
    $$
    X_i = \tau \, r_i, \qquad
    \tilde r_i = r_i + G_i - P_i - X_i + \frac{1}{N}\sum_j \left(P_j + X_j\right)
    $$
    This does not depend on the actor's share at all, so **capture cannot
    switch it off**. That is the point of the rung: a blunt, universal
    mechanism can survive a regime that has captured the targeted one.
    This rung is the full model.
    """
            ),
            tau,
        ]
    )
    return (tau,)


@app.cell
def _(alpha, gamma, kappa, r4_run, rung_view, sigma, simulate, tau, world):
    params = dict(
        **world,
        alpha=alpha.value,
        sigma=sigma.value,
        kappa=kappa.value,
        gamma=gamma.value,
        tau=tau.value,
    )
    r5_run = simulate(**params)
    rung_view(
        r5_run,
        r4_run,
        world["N"],
        new_label=f"rung 5: + redistribution τ = {tau.value:g}",
        prev_label="rung 4 (no redistribution)",
        title="Rung 5",
    )
    return params, r5_run


@app.cell
def _(alt, hhi_effective, mo, np, pl, r1_run, r2_run, r3_run, r4_run, r5_run, verdict, world):
    _rungs = [
        ("1  returns to power", r1_run),
        ("2  + noise", r2_run),
        ("3  + checks", r3_run),
        ("4  + capture", r4_run),
        ("5  + redistribution", r5_run),
    ]
    _names = [_n for _n, _ in _rungs]
    _df = pl.concat(
        [
            pl.DataFrame({"t": np.arange(r.shape[0]), "effective actors": hhi_effective(r), "rung": _n})
            for _n, r in _rungs
        ]
    )
    _chart = (
        alt.Chart(_df)
        .mark_line()
        .encode(
            x=alt.X("t:Q", title="time"),
            y=alt.Y(
                "effective actors:Q",
                title="effective number of actors (1/HHI)",
                scale=alt.Scale(domain=[0, world["N"]]),
            ),
            color=alt.Color("rung:N", title=None, sort=_names),
            tooltip=["rung", "t", alt.Tooltip("effective actors:Q", format=".2f")],
        )
        .properties(width=620, height=300, title="The whole ladder, at the current slider settings")
    )
    _table = pl.DataFrame(
        {
            "rung": _names,
            "final effective actors": [round(float(hhi_effective(r)[-1]), 2) for _, r in _rungs],
            "verdict": [verdict(hhi_effective(r)[-1], world["N"]).split(":")[0].strip("*") for _, r in _rungs],
        }
    )
    mo.vstack(
        [
            mo.md(
                r"""
    ---
    ## The whole ladder

    Every rung on one plot, using the slider settings above. Read it left to
    right as the story of the model: how concentration moves as each mechanism
    is added.
    """
            ),
            _chart,
            mo.ui.table(_table, selection=None),
        ]
    )


@app.cell
def _(mo):
    mo.accordion(
        {
            "Full notation (the finished model)": mo.md(
                r"""
    | Symbol | Meaning | Introduced |
    |---|---|---|
    | $r_i(t)$ | resources held by actor $i$ at step $t$ | world |
    | $R(t) = \sum_j r_j(t)$ | total resources, held constant | world |
    | $N$ | number of actors | world |
    | $g$ | growth rate of new value each step | world |
    | $s_i$ | actor $i$'s *influence* share | rung 1 |
    | $\alpha$ | returns to power | rung 1 |
    | $\sigma$ | size of random shocks | rung 2 |
    | $\kappa$ | accountability: strength of pushback | rung 3 |
    | $\gamma$ | capture: how far the dominant escape pushback | rung 4 |
    | $\tau$ | flat redistribution rate | rung 5 |
    | $\tilde r_i,\ \hat r_i$ | in-between values within one step (before and after the shock) | |

    **The full update**, one step from $r_i(t)$ to $r_i(t+1)$:
    $$
    s_i = \frac{r_i^{\alpha}}{\sum_j r_j^{\alpha}}, \quad
    G_i = g R s_i, \quad
    P_i = \kappa \max\!\left(s_i - \tfrac1N, 0\right)(1 - s_i)^{\gamma} r_i, \quad
    X_i = \tau r_i
    $$
    $$
    \tilde r_i = r_i + G_i - P_i - X_i + \tfrac1N \sum_j (P_j + X_j), \quad
    \hat r_i = \tilde r_i e^{\varepsilon_i - \sigma^2/2}, \quad
    r_i(t+1) = R\,\frac{\hat r_i}{\sum_j \hat r_j}
    $$

    **Effective number of actors** is the inverse Herfindahl–Hirschman index
    of resource shares $p_i = r_i / R$:
    $$
    N_{\text{eff}}(t) = \frac{1}{\sum_i p_i^{2}}
    $$
    It equals $N$ when everyone holds the same amount and $1$ when one actor
    holds everything. Two actors at 50% each give $N_{\text{eff}} = 2$; one at
    90% and nine at about 1.1% each give $N_{\text{eff}} \approx 1.2$.

    **Influence share versus resource share.** When $\alpha > 1$, an actor's
    influence share $s_i$ is larger than its resource share $p_i$, and that gap
    is what compounds. When $\alpha = 1$ they coincide; when $\alpha < 1$, the
    big actors' influence lags their resources, which damps concentration.
    """
            )
        }
    )


@app.cell
def _(mo):
    mo.md(r"""
    ---
    # Beyond the ladder

    The tools below run on the **finished model** (rung 5), using all the
    slider settings above.
    """)


@app.cell
def _(mo):
    q_dial = mo.ui.slider(0.0, 8.0, step=0.1, value=2.0, label="Order q")
    mo.vstack(
        [
            mo.md(
                r"""
    ## A. Counting actors with a dial: Rényi entropy and Hill numbers

    "How many actors matter?" has no single answer; it depends how much you
    care about the big ones versus the small fry. The **Rényi entropy of order
    $q$** makes that choice an explicit dial. With resource shares
    $p_i = r_i / R$:
    $$
    H_q = \frac{1}{1-q}\,\ln \sum_i p_i^{\,q},
    \qquad
    D_q = e^{H_q} = \Big(\sum_i p_i^{\,q}\Big)^{\frac{1}{1-q}}
    $$
    $D_q$ is the **Hill number**: an effective number of actors at that
    setting of the dial. Every $D_q$ equals $N$ when shares are equal and $1$
    under monopoly. In between, they disagree, and the disagreement is
    informative.

    | $q$ | $D_q$ | What it counts |
    |---|---|---|
    | $0$ | number of actors with any share at all | richness: everyone counts, however tiny (always $N$ in this model) |
    | $1$ (limit) | $\exp\!\big(-\sum_i p_i \ln p_i\big)$ | Shannon entropy: each actor weighted by its share |
    | $2$ | $1 / \sum_i p_i^2$ | the inverse Herfindahl index used above. $\sum_i p_i^2$ is the chance that two randomly drawn units of resource belong to the same actor |
    | $\infty$ (limit) | $1 / \max_i p_i$ | Berger–Parker: only the leader matters |

    $D_q$ never increases as $q$ rises. A **flat profile** means power is
    genuinely spread out; a profile that **drops steeply** means many small
    actors exist but a few dominate. The same quantity appears as the
    Laakso–Taagepera *effective number of parties* in political science
    ($q=2$), the *effective number of species* in ecology, and the
    *participation ratio* in physics, where its collapse signals localisation.
    """
            ),
            q_dial,
        ]
    )
    return (q_dial,)


@app.cell
def _(np):
    def hill_number(P, q):
        """Hill number D_q for share rows P (shape (..., N)); handles q=1 and q=inf."""
        P = np.asarray(P, dtype=float)
        if np.isinf(q):
            return 1.0 / P.max(axis=-1)
        if abs(q - 1.0) < 1e-9:
            _logs = np.where(P > 0, P * np.log(np.where(P > 0, P, 1.0)), 0.0)
            return np.exp(-_logs.sum(axis=-1))
        if q == 0:
            return (P > 0).sum(axis=-1).astype(float)
        return (np.where(P > 0, P, 0.0) ** q).sum(axis=-1) ** (1.0 / (1.0 - q))

    return (hill_number,)


@app.cell
def _(alt, hill_number, mo, np, params, pl, q_dial, r5_run, shares):
    _S = shares(r5_run)
    _t = np.arange(_S.shape[0])
    _series = {
        "q = 0": 0.0,
        "q = 1 (Shannon)": 1.0,
        "q = 2 (1/HHI)": 2.0,
        "q = ∞ (1/leader)": np.inf,
        f"q = {q_dial.value:g} (dial)": q_dial.value,
    }
    _ts = pl.concat(
        [
            pl.DataFrame({"t": _t, "D": hill_number(_S, _qv), "order": _name})
            for _name, _qv in _series.items()
        ]
    )
    _time_chart = (
        alt.Chart(_ts)
        .mark_line()
        .encode(
            x=alt.X("t:Q", title="time"),
            y=alt.Y("D:Q", title="effective number of actors D_q", scale=alt.Scale(domain=[0, params["N"]])),
            color=alt.Color("order:N", title=None, sort=list(_series)),
            strokeDash=alt.condition(alt.datum.order == list(_series)[-1], alt.value([5, 3]), alt.value([1, 0])),
            tooltip=["order", "t", alt.Tooltip("D:Q", format=".2f")],
        )
        .properties(width=420, height=260, title="Hill numbers over time")
    )
    _qs = np.concatenate([np.linspace(0, 8, 81)])
    _final = _S[-1]
    _start = _S[0]
    _profile = pl.concat(
        [
            pl.DataFrame({"q": _qs, "D": [hill_number(_P, _qq) for _qq in _qs], "when": _lbl})
            for _P, _lbl in [(_start, "start (t = 0)"), (_final, "end (t = T)")]
        ]
    )
    _prof_chart = (
        alt.Chart(_profile)
        .mark_line()
        .encode(
            x=alt.X("q:Q", title="order q"),
            y=alt.Y("D:Q", title="D_q", scale=alt.Scale(domain=[0, params["N"]])),
            color=alt.Color("when:N", title=None),
            tooltip=[alt.Tooltip("q:Q", format=".1f"), alt.Tooltip("D:Q", format=".2f"), "when"],
        )
        .properties(width=420, height=260, title="Diversity profile")
    )
    _dial_rule = alt.Chart(pl.DataFrame({"q": [q_dial.value]})).mark_rule(strokeDash=[4, 4], color="gray").encode(x="q:Q")
    _d_end = hill_number(_final, q_dial.value)
    mo.vstack(
        [
            mo.hstack([_time_chart, _prof_chart + _dial_rule]),
            mo.md(
                f"At the end of the run: $D_{{{q_dial.value:g}}}$ = **{_d_end:.2f}**, "
                f"$D_1$ = {hill_number(_final, 1.0):.2f}, $D_2$ = {hill_number(_final, 2.0):.2f}, "
                f"$D_\\infty$ = {hill_number(_final, np.inf):.2f}, out of $N$ = {params['N']}."
            ),
        ]
    )


@app.cell
def _(mo, params):
    t0 = mo.ui.slider(0, max(params["T"] - 20, 1), value=min(20, params["T"] - 20), label="Intervene at t₀")
    delta = mo.ui.slider(0.05, 2.0, step=0.05, value=0.5, label="Size δ")
    who = mo.ui.dropdown(
        options=["largest actor", "median actor", "smallest actor"],
        value="median actor",
        label="Intervene on",
    )
    mo.vstack(
        [
            mo.md(
                r"""
    ## B. Causal power: the do-intervention

    **Power, defined causally.** Run the world twice with identical noise:
    once as is, and once with $\operatorname{do}(r_k \mathrel{+}= \delta)$ at
    time $t_0$. Then measure how that intervention propagates. If the gap
    *grows*, the system amplifies power (runaway). If it *shrinks*, the system
    damps it (self-correcting).

    With $r^{\text{do}}$ as the intervened run:
    $$
    \text{amplification}(h) = \frac{r_k^{\text{do}}(t_0{+}h) - r_k(t_0{+}h)}{\delta},
    \qquad
    \text{spillover}(h) = \frac{\sum_{j \ne k} \left| r_j^{\text{do}}(t_0{+}h) - r_j(t_0{+}h)\right|}{\delta}
    $$
    **Amplification** is how much of the nudge the actor still holds, divided
    by $\delta$. Above 1 means power compounds. **Spillover** is how much
    everyone else's resources moved, divided by $\delta$: the actor's causal
    reach into others' outcomes.
    """
            ),
            mo.hstack([who, t0, delta], justify="start"),
        ]
    )
    return delta, t0, who


@app.cell
def _(delta, np, params, pl, r5_run, simulate, t0, who):
    _order = np.argsort(r5_run[t0.value])
    _k = int(
        {"largest actor": _order[-1], "median actor": _order[len(_order) // 2], "smallest actor": _order[0]}[
            who.value
        ]
    )
    _do = simulate(**params, intervene=(t0.value, _k, delta.value))
    _diff = (_do - r5_run)[t0.value + 1 :]
    _others = np.delete(_diff, _k, axis=1)
    effect_df = pl.DataFrame(
        {
            "horizon": np.arange(1, _diff.shape[0] + 1),
            "amplification": _diff[:, _k] / delta.value,
            "spillover": np.abs(_others).sum(axis=1) / delta.value,
        }
    )
    target_actor = _k
    return effect_df, target_actor


@app.cell
def _(alt, effect_df, mo, target_actor):
    _labels = {
        "amplification": f"amplification: how much of δ actor {target_actor} still holds",
        "spillover": "spillover: total change in everyone else",
    }
    _long = effect_df.unpivot(index="horizon", variable_name="measure", value_name="value").with_columns(
        alt_measure=effect_df.unpivot(index="horizon", variable_name="measure", value_name="value")["measure"].replace(_labels)
    )
    _chart = (
        alt.Chart(_long)
        .mark_line()
        .encode(
            x=alt.X("horizon:Q", title="steps after intervention"),
            y=alt.Y("value:Q", title="effect ÷ δ"),
            color=alt.Color(
                "alt_measure:N",
                title=None,
                sort=list(_labels.values()),
                legend=alt.Legend(orient="top", direction="vertical", labelLimit=400),
            ),
            tooltip=[alt.Tooltip("alt_measure:N", title="measure"), "horizon", alt.Tooltip("value:Q", format=".3f")],
        )
        .properties(width=560, height=260, title=f"Effect of do(r_{target_actor} += δ)")
    )
    _rule = alt.Chart().mark_rule(strokeDash=[4, 4], color="gray").encode(y=alt.datum(1))
    _rule_label = (
        alt.Chart()
        .mark_text(align="right", dy=-6, color="gray", fontSize=11)
        .encode(x=alt.datum(_long["horizon"].max()), y=alt.datum(1), text=alt.datum("1 = nudge kept intact"))
    )
    _amp = effect_df["amplification"][-1]
    mo.vstack(
        [
            _chart + _rule + _rule_label,
            mo.md(
                f"Final amplification: **{_amp:.2f}**. "
                + ("The nudge grew: this system rewards early advantage." if _amp > 1 else "The nudge decayed: the system absorbs advantage.")
            ),
        ]
    )


@app.cell
def _(mo):
    run_sweep = mo.ui.run_button(label="Run phase map")
    resolution = mo.ui.slider(6, 25, value=14, label="Grid resolution")
    mo.vstack(
        [
            mo.md(
                r"""
    ## C. Phase map: where are the runaway regions?

    Sweep returns to power $\alpha$ against accountability $\kappa$, holding
    the other parameters at their slider values. Colour is the final
    effective number of actors as a fraction of $N$: dark means one actor
    took everything. Then raise capture $\gamma$ and run it again to watch the
    safe region shrink.
    """
            ),
            mo.hstack([resolution, run_sweep], justify="start"),
        ]
    )
    return resolution, run_sweep


@app.cell
def _(alt, hhi_effective, mo, np, params, pl, resolution, run_sweep, simulate):
    mo.stop(not run_sweep.value, mo.md("_Press **Run phase map** to compute (a few seconds)._"))
    _alphas = np.linspace(0.7, 2.0, resolution.value)
    _kappas = np.linspace(0.0, 1.5, resolution.value)
    _rows = []
    _p = {**params, "T": min(params["T"], 250)}
    for _a in _alphas:
        for _kp in _kappas:
            _R = simulate(**{**_p, "alpha": float(_a), "kappa": float(_kp)})
            _rows.append((float(_a), float(_kp), float(hhi_effective(_R)[-1] / _p["N"])))
    _df = pl.DataFrame(_rows, schema=["alpha", "kappa", "spread"], orient="row")
    _heat = (
        alt.Chart(_df)
        .mark_rect()
        .encode(
            x=alt.X("alpha:O", title="returns to power α", axis=alt.Axis(format=".2f")),
            y=alt.Y("kappa:O", title="accountability κ", sort="descending", axis=alt.Axis(format=".2f")),
            color=alt.Color(
                "spread:Q",
                title="effective actors / N",
                scale=alt.Scale(scheme="viridis", domain=[0, 1]),
            ),
            tooltip=[
                alt.Tooltip("alpha:Q", format=".2f"),
                alt.Tooltip("kappa:Q", format=".2f"),
                alt.Tooltip("spread:Q", format=".2f"),
            ],
        )
        .properties(width=520, height=420, title=f"Capture γ = {params['gamma']}, redistribution τ = {params['tau']}")
    )
    _heat


@app.cell
def _(mo):
    mo.md(r"""
    ---
    ## Things to try

    - **Find the tipping point (rung 1).** Raise $\alpha$ slowly from 0.9.
      Somewhere just above 1 the system flips from damped to runaway.
    - **Luck or structure (rung 2).** Keep the runaway and change the seed a
      few times. The grey and blue curves barely differ, but the winner does.
    - **Accountability can hold it (rung 3).** At $\alpha = 1.5$, raise
      $\kappa$ until power stays spread out.
    - **Capture breaks accountability (rung 4).** Keep that $\kappa$ and raise
      $\gamma$. Past a threshold, the leader escapes the checks and the
      runaway returns, even though accountability is "on paper" unchanged.
      This is Popper's worry in model form: the problem isn't who rules, it's
      whether they stay removable.
    - **A blunt tool survives capture (rung 5).** With $\gamma$ high enough to
      break the checks, add a small $\tau$. Redistribution does not depend on
      who is dominant, so capture cannot switch it off.
    - **Early luck vs. structure (B).** In a runaway regime, nudge the
      smallest actor and see whether a small advantage at $t_0$ decides the
      winner.

    **Extensions worth building.** This ladder is a single path. The natural
    next step is to **branch**: from rung 3, one branch makes the influence
    network sparse rather than all-to-all, so power can flow through specific
    edges; another adds periodic elections that reset some edges; a third lets
    actors *invest* in raising their own $\alpha$ or $\gamma$. Because every
    rung is just `simulate` with one more switch turned on, a branch is one
    new keyword and one new cell.
    """)


if __name__ == "__main__":
    app.run()
