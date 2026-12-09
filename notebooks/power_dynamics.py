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
    # Power as causal influence over time

    A toy **dynamic Bayesian network** of power. Each of $N$ actors has resources
    $r_i(t)$. Those are the nodes. Every node at time $t$ feeds every node at
    $t+1$ through four mechanisms:

    1. **Influence.** Actor $i$ captures a share of new value proportional to
       $r_i^{\alpha}$. With $\alpha > 1$, power has *increasing returns*:
       being big makes you disproportionately bigger.
    2. **Checks.** Everyone else pushes back on any actor above an equal share,
       with strength $\kappa$ (accountability). The pushback is redistributed.
    3. **Capture.** A dominant actor can weaken the checks on itself:
       pushback is scaled by $(1 - \text{share}_i)^{\gamma}$. Large $\gamma$
       means the powerful control their own parents in the graph.
    4. **Redistribution** at a flat rate $\tau$, plus random shocks $\sigma$.

    Total resources are held fixed, so only **relative** power matters.

    **Power, defined causally.** We run the world twice with identical noise:
    once as is, and once with $\operatorname{do}(r_k \mathrel{+}= \delta)$ at
    time $t_0$. Then we measure how that intervention propagates.
    If the gap *grows*, the system amplifies power (runaway).
    If it *shrinks*, the system damps it (self-correcting).
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## The update equations

    **Notation**

    | Symbol | Meaning | Slider |
    |---|---|---|
    | $r_i(t)$ | resources held by actor $i$ at step $t$ (their wealth, or stock of power) | |
    | $R(t) = \sum_j r_j(t)$ | total resources, held constant | |
    | $N$ | number of actors | Actors N |
    | $s_i$ | actor $i$'s *influence* share | |
    | $\alpha$ | returns to power | α |
    | $g$ | growth rate of new value each step | Growth g |
    | $\kappa$ | accountability: strength of pushback | κ |
    | $\gamma$ | capture: how far the dominant escape pushback | γ |
    | $\tau$ | flat redistribution rate | τ |
    | $\sigma$ | size of random shocks | σ |
    | $\tilde r_i,\ \hat r_i$ | in-between values within one step (before and after the shock) | |

    **Effective number of actors** (the "Concentration" chart and the phase map)
    is the inverse of the Herfindahl–Hirschman index of resource shares:
    $$
    N_{\text{eff}}(t) = \frac{1}{\sum_i \left(\dfrac{r_i(t)}{R(t)}\right)^{2}}
    $$
    It equals $N$ when everyone holds the same amount and $1$ when one actor
    holds everything. Two actors at 50% each give $N_{\text{eff}} = 2$; one at
    90% and nine at about 1.1% each give $N_{\text{eff}} \approx 1.2$.
    The phase map colours by $N_{\text{eff}} / N$.

    Each step takes $r_i(t)$ to $r_i(t+1)$ as follows.

    **Influence share.** How much of the new value actor $i$ captures:
    $$
    s_i = \frac{r_i^{\alpha}}{\sum_j r_j^{\alpha}}
    $$

    **Gain** from that influence, with growth rate $g$:
    $$
    G_i = g \, R \, s_i
    $$

    **Checks.** Pushback applies only above an equal share, and capture $\gamma$
    lets a dominant actor escape it:
    $$
    e_i = \max\!\left(s_i - \tfrac{1}{N},\ 0\right), \qquad
    P_i = \kappa \, e_i \, (1 - s_i)^{\gamma} \, r_i
    $$

    **Redistribution** at a flat rate: $X_i = \tau \, r_i$.

    **Combine.** Pushback and tax are pooled and shared equally:
    $$
    \tilde r_i = r_i + G_i - P_i - X_i + \frac{1}{N}\sum_j \left(P_j + X_j\right)
    $$

    **Shocks**, mean-preserving, with $\varepsilon_i \sim \mathcal N(0, \sigma^2)$:
    $$
    \hat r_i = \tilde r_i \, e^{\varepsilon_i - \sigma^2/2}
    $$

    **Renormalise** so total resources stay fixed:
    $$
    r_i(t+1) = R(t)\,\frac{\hat r_i}{\sum_j \hat r_j}
    $$

    **The plotted share** is simply $\text{share}_i(t) = r_i(t) / R(t)$.
    Note the difference from $s_i$: when $\alpha > 1$, an actor's *influence*
    share $s_i$ is larger than its *resource* share, and that gap is what
    compounds. When $\alpha = 1$ they coincide; when $\alpha < 1$, the big
    actors' influence lags their resources, which damps concentration.

    **The intervention** in section 2 replaces $r_k(t_0)$ with $r_k(t_0) + \delta$
    and reruns with the same $\varepsilon$. With $r^{\text{do}}$ as that run:
    $$
    \text{amplification}(h) = \frac{r_k^{\text{do}}(t_0{+}h) - r_k(t_0{+}h)}{\delta},
    \qquad
    \text{spillover}(h) = \frac{\sum_{j \ne k} \left| r_j^{\text{do}}(t_0{+}h) - r_j(t_0{+}h)\right|}{\delta}
    $$
    """)


@app.cell
def _(mo):
    n_actors = mo.ui.slider(5, 50, value=20, label="Actors N")
    alpha = mo.ui.slider(0.6, 2.0, step=0.05, value=1.2, label="Returns to power α")
    kappa = mo.ui.slider(0.0, 1.5, step=0.05, value=0.3, label="Accountability κ")
    gamma = mo.ui.slider(0.0, 12.0, step=0.5, value=2.0, label="Capture γ")
    tau = mo.ui.slider(0.0, 0.1, step=0.005, value=0.0, label="Redistribution τ")
    growth = mo.ui.slider(0.01, 0.2, step=0.01, value=0.05, label="Growth g")
    sigma = mo.ui.slider(0.0, 0.3, step=0.01, value=0.05, label="Noise σ")
    steps = mo.ui.slider(50, 600, step=50, value=300, label="Time steps T")
    seed = mo.ui.number(0, 9999, value=0, label="Seed")
    mo.vstack(
        [
            mo.md("### Parameters"),
            mo.hstack([alpha, kappa, gamma], justify="start"),
            mo.hstack([tau, growth, sigma], justify="start"),
            mo.hstack([n_actors, steps, seed], justify="start"),
        ]
    )
    return alpha, gamma, growth, kappa, n_actors, seed, sigma, steps, tau


@app.cell
def _(np):
    def simulate(N, T, alpha, growth, tau, kappa, gamma, sigma, seed, intervene=None):
        """Return resources array of shape (T+1, N).

        intervene = (t0, actor, delta) applies do(r_actor += delta) at step t0.
        Shocks are drawn up front so the factual and counterfactual runs share them.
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

    return hhi_effective, shares, simulate


@app.cell
def _(alpha, gamma, growth, kappa, n_actors, seed, sigma, steps, tau):
    params = dict(
        N=n_actors.value,
        T=steps.value,
        alpha=alpha.value,
        growth=growth.value,
        tau=tau.value,
        kappa=kappa.value,
        gamma=gamma.value,
        sigma=sigma.value,
        seed=int(seed.value),
    )
    return (params,)


@app.cell
def _(hhi_effective, np, params, pl, shares, simulate):
    base = simulate(**params)
    _s = shares(base)
    share_df = pl.DataFrame(
        {
            "t": np.repeat(np.arange(_s.shape[0]), _s.shape[1]),
            "actor": np.tile(np.arange(_s.shape[1]), _s.shape[0]),
            "share": _s.ravel(),
        }
    )
    conc_df = pl.DataFrame(
        {
            "t": np.arange(_s.shape[0]),
            "top share": _s.max(axis=1),
            "effective actors": hhi_effective(base),
        }
    )
    return base, conc_df, share_df


@app.cell
def _(alt, conc_df, mo, params, share_df):
    _lines = (
        alt.Chart(share_df)
        .mark_line(strokeWidth=1, opacity=0.7)
        .encode(
            x=alt.X("t:Q", title="time"),
            y=alt.Y("share:Q", title="share of resources"),
            color=alt.Color("actor:N", legend=None),
            tooltip=["actor", "t", alt.Tooltip("share:Q", format=".3f")],
        )
        .properties(width=420, height=260, title="Each actor's share")
    )
    _eff = (
        alt.Chart(conc_df)
        .mark_line(color="#4c78a8")
        .encode(
            x=alt.X("t:Q", title="time"),
            y=alt.Y(
                "effective actors:Q",
                title="effective number of actors (1/HHI)",
                scale=alt.Scale(domain=[0, params["N"]]),
            ),
            tooltip=["t", alt.Tooltip("effective actors:Q", format=".2f")],
        )
        .properties(width=420, height=260, title="Concentration")
    )
    _final = conc_df["effective actors"][-1]
    _verdict = (
        "**Runaway:** power has concentrated."
        if _final < 2
        else "**Damped:** power stays spread out."
        if _final > 0.6 * params["N"]
        else "**In between:** partial concentration."
    )
    mo.vstack(
        [
            mo.md("## 1. What happens"),
            mo.hstack([_lines, _eff]),
            mo.md(
                f"{_verdict} Final effective number of actors: **{_final:.2f}** of {params['N']}."
            ),
        ]
    )


@app.cell
def _(mo):
    q_dial = mo.ui.slider(0.0, 8.0, step=0.1, value=2.0, label="Order q")
    mo.vstack(
        [
            mo.md(
                r"""
    ## 1b. Counting actors with a dial: Rényi entropy and Hill numbers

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
def _(alt, base, hill_number, mo, np, params, pl, q_dial, shares):
    _S = shares(base)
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
    ## 2. Causal power: the do-intervention

    Give one actor a nudge $\delta$ at $t_0$, rerun with the same shocks, and
    track the difference. **Amplification** is how much of the nudge the actor
    still holds, divided by $\delta$. Above 1 means power compounds.
    **Spillover** is how much everyone else's resources moved, divided by $\delta$:
    the actor's causal reach into others' outcomes.
    """
            ),
            mo.hstack([who, t0, delta], justify="start"),
        ]
    )
    return delta, t0, who


@app.cell
def _(base, delta, np, params, pl, simulate, t0, who):
    _order = np.argsort(base[t0.value])
    _k = int(
        {"largest actor": _order[-1], "median actor": _order[len(_order) // 2], "smallest actor": _order[0]}[
            who.value
        ]
    )
    _do = simulate(**params, intervene=(t0.value, _k, delta.value))
    _diff = (_do - base)[t0.value + 1 :]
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
    ## 3. Phase map: where are the runaway regions?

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
    ## Things to try

    - **Find the tipping point.** Set $\kappa = 0$ and raise $\alpha$ slowly
      from 0.9. Somewhere just above 1 the system flips from damped to runaway.
    - **Accountability can hold it.** At $\alpha = 1.5$, raise $\kappa$ until
      power stays spread out.
    - **Capture breaks accountability.** Keep that $\kappa$ and raise $\gamma$.
      Past a threshold, the leader escapes the checks and the runaway returns,
      even though accountability is "on paper" unchanged. This is Popper's
      worry in model form: the problem isn't who rules, it's whether they stay
      removable.
    - **Early luck vs. structure.** In section 2, nudge the smallest actor
      in a runaway regime and see whether a small advantage at $t_0$ decides
      the winner.

    **Extensions worth building:** make the influence network sparse rather
    than all-to-all, so power can flow through specific edges; add periodic
    elections that reset some edges; or replace the fixed $\alpha$ with
    actors who can *invest* in raising their own $\alpha$ or $\gamma$.
    """)


if __name__ == "__main__":
    app.run()
