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
    # Returns to power as an incentive to innovate

    A companion to `power_dynamics.py`. There, returns to power $\alpha$ could
    only reshuffle a fixed pie: total wealth was held constant, so higher
    $\alpha$ meant concentration and nothing else.

    Here we test the capitalist counter-argument: **if winners keep more,
    more people try to win, and trying to win means innovating.** Innovation
    is the only thing that grows total wealth, so $\alpha$ now has a benefit
    as well as a cost.

    The question is whether there is a range of $\alpha$ that raises total
    wealth *and* the wealth of the median and the poorest actor, and what
    happens to that range when accountability is weak or incumbents can
    block challengers.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## The model

    Each of $N$ actors holds resources $r_i(t)$, with total $R(t) = \sum_j r_j$.
    Unlike the power notebook, **$R$ is not held fixed.** Each step:

    **1. Rent by influence (zero-sum).** Influence share
    $s_i = r_i^{\alpha} / \sum_j r_j^{\alpha}$, as before. A fraction $\rho$ of
    everyone's resources is collected and handed out by influence:
    $$
    r_i \leftarrow (1 - \rho)\, r_i + \rho\, R\, s_i
    $$
    At $\alpha = 1$ this changes nothing; above 1 it moves wealth to the big.

    **2. Checks and redistribution (zero-sum)**, exactly as in the power notebook:
    $P_i = \kappa \max(s_i - \tfrac1N, 0)(1 - s_i)^{\gamma} r_i$ and $X_i = \tau r_i$,
    pooled and shared equally.

    **3. Innovation effort.** Each actor innovates this step with probability
    $e_i$, set by the **effort rule** (below). With the fixed rule:
    $$
    e_i = \eta\, \alpha^{\mu}\, e^{-d\,\text{gap}_i},
    \qquad \text{gap}_i = \ln \frac{r_{\max}}{r_i}
    $$
    - $\alpha^{\mu}$ is the **incentive**: the more winners keep, the harder
      everyone tries. $\mu$ is how strongly effort responds; $\mu = 0$
      switches the incentive off.
    - $e^{-d\,\text{gap}_i}$ is **discouragement**: actors far behind the
      leader expect the leader to capture their gains, so they try less.
    - The leader instead faces **complacency**: its effort is
      $\eta\,\alpha^{\mu} e^{-c\,\text{lead}}$, where
      $\text{lead} = \ln(r_{(1)}/r_{(2)})$ is its margin over the runner-up.
      A comfortable monopolist has little reason to innovate.

    **3b. Risk.** Effort $e_i$ is the chance of *attempting*. An attempt costs
    $k\,R/N$ (a fraction $k$ of the average actor's wealth), paid whether or not
    it works, and is only possible if that cost is at most half the actor's
    cash. It succeeds with probability $q$. The expected payoff of an attempt,
    in units of average wealth, is $qJ - k$ (before spillover). With $q = 1$
    and $k = 0$, innovation is free and certain, as in the first version.

    **4. Blocking.** A challenger's success is blocked with probability
    $b\, s_{\text{leader}}$: a dominant incumbent can buy out, sue or regulate
    away new entrants.

    **5. New wealth.** A successful innovation creates value
    $V = J\, R / N$ (a fixed fraction $J$ of the *average* actor's wealth,
    so a small actor's breakthrough can leapfrog a large one). The innovator
    keeps $(1 - \phi)V$; the rest spills over equally to everyone, because
    ideas leak:
    $$
    r_i \leftarrow r_i + (1-\phi)\,V_i + \frac{\phi}{N}\sum_j V_j
    $$

    **6. Shocks**, mean-preserving: $r_i \leftarrow r_i\, e^{\varepsilon_i - \sigma^2/2}$,
    $\varepsilon_i \sim \mathcal N(0, \sigma^2)$. (Here, with no rescaling,
    the $-\sigma^2/2$ term matters: it stops noise from growing the economy.)

    Steps 1, 2 only move wealth around. **Only innovation (step 5) creates it.**
    """)


@app.cell
def _(mo):
    # power side
    n_actors = mo.ui.slider(5, 50, value=20, label="Actors N")
    alpha = mo.ui.slider(0.5, 2.0, step=0.05, value=1.2, label="Returns to power α")
    rent = mo.ui.slider(0.0, 0.2, step=0.01, value=0.05, label="Rent rate ρ")
    kappa = mo.ui.slider(0.0, 1.5, step=0.05, value=0.3, label="Accountability κ")
    gamma = mo.ui.slider(0.0, 12.0, step=0.5, value=2.0, label="Capture γ")
    tau = mo.ui.slider(0.0, 0.1, step=0.005, value=0.0, label="Redistribution τ")
    # innovation side
    eta = mo.ui.slider(0.0, 0.2, step=0.005, value=0.05, label="Base innovation rate η")
    mu = mo.ui.slider(0.0, 4.0, step=0.1, value=1.0, label="Incentive strength μ")
    disc = mo.ui.slider(0.0, 4.0, step=0.1, value=1.0, label="Discouragement d")
    compl = mo.ui.slider(0.0, 4.0, step=0.1, value=1.0, label="Leader complacency c")
    jump = mo.ui.slider(0.0, 2.0, step=0.05, value=0.5, label="Innovation size J")
    spill = mo.ui.slider(0.0, 1.0, step=0.05, value=0.3, label="Spillover φ")
    block = mo.ui.slider(0.0, 1.0, step=0.05, value=0.0, label="Incumbent blocking b")
    q_success = mo.ui.slider(0.05, 1.0, step=0.05, value=1.0, label="Success probability q")
    attempt_cost = mo.ui.slider(0.0, 1.0, step=0.05, value=0.0, label="Attempt cost k")
    # run
    sigma = mo.ui.slider(0.0, 0.3, step=0.01, value=0.05, label="Noise σ")
    steps = mo.ui.slider(50, 600, step=50, value=300, label="Time steps T")
    seed = mo.ui.number(0, 9999, value=0, label="Seed")
    effort_rule = mo.ui.dropdown(
        options={"Fixed rule: effort rises with α": "fixed"},
        value="Fixed rule: effort rises with α",
        label="Effort rule",
    )
    mo.vstack(
        [
            mo.md("## Parameters\n**Power**"),
            mo.hstack([alpha, rent, n_actors], justify="start"),
            mo.hstack([kappa, gamma, tau], justify="start"),
            mo.md("**Innovation**"),
            mo.hstack([effort_rule], justify="start"),
            mo.hstack([eta, mu, jump], justify="start"),
            mo.hstack([disc, compl, spill], justify="start"),
            mo.hstack([block, q_success, attempt_cost], justify="start"),
            mo.md("**Run**"),
            mo.hstack([sigma, steps, seed], justify="start"),
        ]
    )
    return (
        alpha,
        attempt_cost,
        block,
        compl,
        disc,
        effort_rule,
        eta,
        gamma,
        jump,
        kappa,
        mu,
        n_actors,
        q_success,
        rent,
        seed,
        sigma,
        spill,
        steps,
        tau,
    )


@app.cell
def _(mo):
    _items = {
        "Returns to power α": r"""
    Bends influence away from proportional:
    $$s_i = \frac{r_i^{\alpha}}{\sum_j r_j^{\alpha}}$$
    It also sets the incentive in the effort rule, through the factor $\alpha^{\mu}$.
    **Raising it:** big actors capture more rent, *and* everyone tries harder.
    At $\alpha = 1$, $s_i$ equals the plain resource share $r_i / R$.
    """,
        "Rent rate ρ": r"""
    A fraction $\rho$ of everyone's resources is pooled and handed back by influence share:
    $$r_i \leftarrow (1 - \rho)\, r_i + \rho\, R\, s_i$$
    Zero-sum: it moves wealth, never creates it. Net gain for actor $i$ is
    $\rho R\,(s_i - r_i/R)$, positive only for actors whose influence exceeds their resources.
    **Raising it:** returns to power act faster.
    """,
        "Accountability κ": r"""
    Pushback on any actor whose influence share is above equal:
    $$P_i = \kappa\, \max\!\left(s_i - \tfrac{1}{N},\, 0\right) (1 - s_i)^{\gamma}\, r_i$$
    The pushback is pooled and shared equally:
    $$r_i \leftarrow r_i - P_i + \frac{1}{N}\sum_j P_j$$
    **Raising it:** dominant actors are pulled back toward the pack, which keeps
    the race open and stops discouragement from setting in.
    """,
        "Capture γ": r"""
    Lets a dominant actor escape pushback, through the factor $(1 - s_i)^{\gamma}$ in $P_i$
    above. The *effective* accountability facing an actor with influence share $s$ is
    $$\kappa_{\text{eff}}(s) = \kappa\,(1 - s)^{\gamma}$$
    $\gamma = 0$: checks apply equally to everyone. Large $\gamma$: checks fade as an actor
    grows, so the biggest are the least accountable.
    **Raising it:** creates a tipping point; past it, the leader locks in.
    """,
        "Redistribution τ": r"""
    A flat tax, pooled and shared equally:
    $$X_i = \tau\, r_i, \qquad r_i \leftarrow r_i - X_i + \frac{1}{N}\sum_j X_j$$
    **Raising it:** flattens wealth whatever the influence shares are.
    """,
        "Effort: base rate η, incentive μ, discouragement d, complacency c": r"""
    Each step, actor $i$ innovates with probability $e_i$ (capped at 1). For every actor
    except the leader:
    $$e_i = \eta\, \alpha^{\mu}\, e^{-d\,\text{gap}_i}, \qquad \text{gap}_i = \ln\frac{r_{\max}}{r_i}$$
    For the leader:
    $$e_{\text{leader}} = \eta\, \alpha^{\mu}\, e^{-c\,\text{lead}}, \qquad \text{lead} = \ln\frac{r_{(1)}}{r_{(2)}}$$
    where $r_{(1)}, r_{(2)}$ are the largest and second-largest resources.

    - $\eta$: innovation rate when $\alpha = 1$ and no one is behind.
    - $\mu$: how strongly effort responds to $\alpha$; $\mu = 0$ switches the incentive off.
    - $d$: how fast laggards give up as they fall behind.
    - $c$: how fast a comfortable leader stops trying.
    """,
        "Risk: success probability q and attempt cost k": r"""
    Each step, actor $i$ attempts with probability $e_i$, but only if it can afford to:
    $$\text{cost} = k\,\frac{R}{N} \le \tfrac12\, r_i$$
    The cost is paid on every attempt. The attempt succeeds with probability $q$:
    $$r_i \leftarrow r_i - k\,\tfrac{R}{N}\,\mathbb 1[\text{attempt}], \qquad
    \Pr(\text{success} \mid \text{attempt}) = q$$
    Expected value of one attempt, in units of average wealth: $qJ - k$
    (the innovator keeps $(1-\phi)$ of the $qJ$). The fixed effort rule ignores
    this, so with $qJ < k$ actors keep making losing bets; a best-response rule
    would stop them.
    """,
        "Incumbent blocking b": r"""
    Each successful innovation by a non-leader is blocked with probability
    $$\Pr(\text{blocked}) = b\, s_{\text{leader}}$$
    so the more dominant the leader, the more challengers it suppresses.
    The leader's own innovations are never blocked.
    """,
        "Innovation size J and spillover φ": r"""
    A successful (unblocked) innovation creates new wealth
    $$V_i = J\, \frac{R}{N}$$
    a fixed fraction of the *average* actor's wealth, so a small actor's breakthrough
    is a big jump for it. The innovator keeps $(1 - \phi)$; the rest is shared equally:
    $$r_i \leftarrow r_i + (1 - \phi)\, V_i + \frac{\phi}{N} \sum_j V_j$$
    This is the only step that changes total wealth $R$.
    """,
        "Noise σ": r"""
    Mean-preserving multiplicative shocks:
    $$r_i \leftarrow r_i\, e^{\varepsilon_i - \sigma^2/2}, \qquad \varepsilon_i \sim \mathcal N(0, \sigma^2)$$
    The $-\sigma^2/2$ makes $E[e^{\varepsilon_i - \sigma^2/2}] = 1$, so luck adds
    variation without growing the economy on average.
    """,
        "Actors N, time steps T, seed": r"""
    $N$ actors start with resources drawn from a lognormal distribution
    ($\ln r_i \sim \mathcal N(0, 0.3^2)$), rescaled so the average is 1.
    $T$ is the number of steps. The seed fixes all random draws, so the same
    settings always give the same run.
    """,
        "Land (section 3): ψ, θ, i, m": r"""
    One unit of land, with holdings $h_i$ ($\sum_i h_i = 1$), first owned in proportion to starting wealth.

    - **Ground rent** $\psi$: total rent per step is $G = \psi R$. Each actor pays
      $\min(G/N,\ r_i/2)$; owners collect the total $C$ in proportion to $h_i$.
    - **Land value tax** $\theta$: a share $\theta$ of $C$ is shared equally instead:
      $$r_i \leftarrow r_i - \text{paid}_i + \theta\,\frac{C}{N} + (1-\theta)\,C\,h_i$$
    - **Price** (capitalised after-tax rent, discount rate $i$):
      $$P = \frac{(1-\theta)\,\psi\,R}{i}$$
    - **Market** (turnover $m$): buyers bid $m\,\frac{(\text{nw}_i)^{\alpha}}{\sum_j (\text{nw}_j)^{\alpha}}$,
      capped so nobody spends more than half their cash; everyone sells in proportion to $h_i$;
      buyers pay $P$ per unit.
    - **Net worth** $\text{nw}_i = r_i + h_i P$, which sets influence $s_i$ when land is on.
    """,
        "Measures shown in the charts": r"""
    - **Growth per step** of a quantity $x$ over the run: $\;g = \frac{1}{T} \ln \frac{x(T)}{x(0)}$,
      for total wealth $R$, the median actor's wealth and the poorest actor's wealth.
    - **Effective number of actors**: $\;N_{\text{eff}} = 1 \big/ \sum_i p_i^2$, with resource
      shares $p_i = r_i / R$. Equals $N$ when equal, 1 under monopoly.
    - **Innovation rate**: the fraction of actors whose innovation succeeds in a step,
      averaged over a 20-step window.
    - **Wealth relative to $t = 0$**: each series divided by its own starting value.
      The "richest" and "poorest" lines follow whoever holds that rank at each step,
      not one fixed actor.
    """,
    }
    mo.vstack(
        [
            mo.md("### Formulas for every term"),
            mo.accordion({_k: mo.md(_v) for _k, _v in _items.items()}, multiple=True),
        ]
    )


@app.cell
def _(np):
    def effort_fixed(r, s, alpha, p):
        """Fixed rule: e_i = eta * alpha^mu * exp(-d * gap_i); leader uses complacency instead.

        r: resources, s: influence shares, p: parameter dict.
        Returns innovation probabilities in [0, 1].
        """
        _lead_idx = int(np.argmax(r))
        _srt = np.sort(r)
        _base = p["eta"] * alpha ** p["mu"]
        _gap = np.log(r.max() / r)
        _e = _base * np.exp(-p["disc"] * _gap)
        _lead = np.log(_srt[-1] / _srt[-2]) if len(r) > 1 else 0.0
        _e[_lead_idx] = _base * np.exp(-p["compl"] * _lead)
        return np.clip(_e, 0.0, 1.0)

    # Planned: a best-response rule, where each actor compares the expected
    # reward of innovating (which depends on alpha, spillover, blocking and its
    # position) with a cost, and innovates when reward exceeds cost. It will
    # plug in here with the same signature and be added to the dropdown.
    EFFORT_RULES = {"fixed": effort_fixed}
    return (EFFORT_RULES,)


@app.cell
def _(np):
    def simulate(p, effort_fn, alpha=None, seed=None, land=None):
        """Run the model.

        Returns a dict of arrays: R (T+1, N) produced wealth, H (T+1, N) land
        holdings, P (T+1,) land price, NW (T+1, N) net worth, E (T, N) effort,
        S (T, N) successes, G (T,) ground rent paid each step, V (T,) new wealth
        created each step.

        land: None (no land; the model in sections 1 and 2) or a dict with
        psi (ground rent per step, as a fraction of total produced wealth),
        theta (land value tax on ground rent),
        i (discount rate) and m (fraction of land changing hands each step).
        """
        _alpha = p["alpha"] if alpha is None else alpha
        _seed = p["seed"] if seed is None else seed
        N, T = p["N"], p["T"]
        _rng = np.random.default_rng(_seed)
        _r = _rng.lognormal(0.0, 0.3, N)
        _r = _r / _r.mean()
        _eps = _rng.normal(0.0, p["sigma"], (T, N))
        _u = _rng.random((T, N))
        _ub = _rng.random((T, N))
        _uq = _rng.random((T, N))  # drawn last, so runs with q = 1 match earlier versions exactly
        _has_land = land is not None and land["psi"] > 0
        # land: one unit in total, first owned in proportion to starting wealth
        _h = _r / _r.sum() if _has_land else np.zeros(N)
        if _has_land:
            _price = (1.0 - land["theta"]) * land["psi"] * _r.sum() / land["i"]
        else:
            _price = 0.0
        _R = np.empty((T + 1, N))
        _H = np.empty((T + 1, N))
        _P = np.empty(T + 1)
        _R[0], _H[0], _P[0] = _r, _h, _price
        _E = np.empty((T, N))
        _S = np.zeros((T, N), dtype=bool)
        _G = np.zeros(T)
        _Vt = np.zeros(T)
        _idx = np.arange(N)
        for _t in range(T):
            _tot = _r.sum()
            _nw = _r + _h * _price  # net worth: produced wealth plus land at market price
            _w = _nw**_alpha
            _s = _w / _w.sum()
            # 1. rent by influence (zero-sum)
            _r = _r - p["rent"] * _r + p["rent"] * _tot * _s
            # 2. checks and redistribution (zero-sum; land is out of their reach)
            _ex = np.clip(_s - 1.0 / N, 0.0, None)
            _push = p["kappa"] * _ex * (1.0 - _s) ** p["gamma"] * _r
            _tx = p["tau"] * _r
            _r = _r - _push - _tx + (_push.sum() + _tx.sum()) / N
            # 3. effort: attempt with probability e_i, if the attempt is affordable
            _e = effort_fn(_r + _h * _price, _s, _alpha, p)
            _cost = p.get("cost", 0.0) * _tot / N
            _afford = _cost <= 0.5 * _r
            _attempt = (_u[_t] < _e) & _afford
            _r = _r - _cost * _attempt  # the cost is spent whether or not it works
            _succ = _attempt & (_uq[_t] < p.get("q", 1.0))
            # 4. blocking of challengers
            _leader = int(np.argmax(_r + _h * _price))
            _blocked = (_ub[_t] < p["block"] * _s[_leader]) & (_idx != _leader)
            _succ &= ~_blocked
            # 5. new wealth
            _V = p["jump"] * _tot / N * _succ
            _Vsum = _V.sum()
            _r = _r + (1.0 - p["spill"]) * _V + p["spill"] * _Vsum / N
            _Vt[_t] = _Vsum
            # 5b. ground rent psi * R: everyone needs an equal plot (1/N) and pays
            # G/N for it (capped at half their cash, so nobody goes negative).
            # Owners collect in proportion to holdings; a land value tax theta takes
            # that share of the rent and divides it equally among everyone.
            if _has_land:
                _ground = land["psi"] * _r.sum()
                _paid = np.minimum(_ground / N, 0.5 * _r)
                _coll = _paid.sum()
                _r = _r - _paid + land["theta"] * _coll / N + (1.0 - land["theta"]) * _coll * _h
                _G[_t] = _coll
            # 6. shocks (to produced wealth)
            _r = _r * np.exp(_eps[_t] - p["sigma"] ** 2 / 2)
            # 7. land price and land market
            if _has_land:
                # capitalised value: after-tax ground rent per unit of land, divided by the discount rate
                _price = (1.0 - land["theta"]) * land["psi"] * _r.sum() / land["i"]
                if _price > 0:
                    _nw2 = _r + _h * _price
                    _bw = _nw2**_alpha
                    _buy = land["m"] * _bw / _bw.sum()
                    _buy = np.minimum(_buy, 0.5 * _r / _price)  # can't spend more than half your cash
                    _sell = _buy.sum() * _h  # turnover: everyone sells in proportion to holdings
                    _dh = _buy - _sell
                    _h = _h + _dh
                    _r = _r - _price * _dh
            _R[_t + 1], _H[_t + 1], _P[_t + 1] = _r, _h, _price
            _E[_t] = _e
            _S[_t] = _succ
        _NW = _R + _H * _P[:, None]
        return {"R": _R, "H": _H, "P": _P, "NW": _NW, "E": _E, "S": _S, "G": _G, "V": _Vt}

    def growth_rates(R):
        """Per-step log growth of total, median and poorest wealth over the run."""
        _T = R.shape[0] - 1
        return {
            "total": np.log(R[-1].sum() / R[0].sum()) / _T,
            "median": np.log(np.median(R[-1]) / np.median(R[0])) / _T,
            "poorest": np.log(R[-1].min() / R[0].min()) / _T,
        }

    def eff_actors(R):
        _s = R / R.sum(axis=-1, keepdims=True)
        return 1.0 / (_s**2).sum(axis=-1)

    return eff_actors, growth_rates, simulate


@app.cell
def _(
    EFFORT_RULES,
    alpha,
    attempt_cost,
    block,
    compl,
    disc,
    effort_rule,
    eta,
    gamma,
    jump,
    kappa,
    mu,
    n_actors,
    q_success,
    rent,
    seed,
    sigma,
    spill,
    steps,
    tau,
):
    params = dict(
        N=n_actors.value,
        T=steps.value,
        alpha=alpha.value,
        rent=rent.value,
        kappa=kappa.value,
        gamma=gamma.value,
        tau=tau.value,
        eta=eta.value,
        mu=mu.value,
        disc=disc.value,
        compl=compl.value,
        jump=jump.value,
        spill=spill.value,
        block=block.value,
        q=q_success.value,
        cost=attempt_cost.value,
        sigma=sigma.value,
        seed=int(seed.value),
    )
    effort_fn = EFFORT_RULES[effort_rule.value]
    return effort_fn, params


@app.cell
def _(eff_actors, effort_fn, growth_rates, np, params, pl, simulate):
    run = simulate(params, effort_fn)
    _R = run["R"]
    _t = np.arange(_R.shape[0])
    wealth_df = pl.concat(
        [
            pl.DataFrame({"t": _t, "wealth": _R.sum(axis=1) / _R[0].sum(), "series": "total"}),
            pl.DataFrame({"t": _t, "wealth": np.median(_R, axis=1) / np.median(_R[0]), "series": "median actor"}),
            pl.DataFrame({"t": _t, "wealth": _R.min(axis=1) / _R[0].min(), "series": "poorest actor"}),
            pl.DataFrame({"t": _t, "wealth": _R.max(axis=1) / _R[0].max(), "series": "richest actor"}),
        ]
    )
    _innov = run["S"].mean(axis=1)
    _window = 20
    _smooth = np.convolve(_innov, np.ones(_window) / _window, mode="same")
    activity_df = pl.DataFrame(
        {
            "t": np.arange(1, _R.shape[0]),
            "innovation rate": _smooth,
            "effective actors / N": eff_actors(_R[1:]) / params["N"],
        }
    )
    run_growth = growth_rates(_R)
    return activity_df, run, run_growth, wealth_df


@app.cell
def _(activity_df, alt, mo, params, run, run_growth, wealth_df):
    _order = ["total", "richest actor", "median actor", "poorest actor"]
    _wealth = (
        alt.Chart(wealth_df)
        .mark_line()
        .encode(
            x=alt.X("t:Q", title="time"),
            y=alt.Y("wealth:Q", title="wealth relative to t = 0", scale=alt.Scale(type="log")),
            color=alt.Color(
                "series:N", title=None, sort=_order, legend=alt.Legend(orient="top", columns=2, labelLimit=200)
            ),
            tooltip=["series", "t", alt.Tooltip("wealth:Q", format=".2f")],
        )
        .properties(width=420, height=260, title="Absolute wealth (log scale)")
    )
    _act_long = activity_df.unpivot(index="t", variable_name="measure", value_name="value")
    _activity = (
        alt.Chart(_act_long)
        .mark_line()
        .encode(
            x=alt.X("t:Q", title="time"),
            y=alt.Y("value:Q", title="fraction", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("measure:N", title=None, legend=alt.Legend(orient="top", labelLimit=200)),
            tooltip=["measure", "t", alt.Tooltip("value:Q", format=".3f")],
        )
        .properties(width=420, height=260, title="Innovation (20-step average) and spread of power")
    )
    _n_innov = int(run["S"].sum())
    mo.vstack(
        [
            mo.md("## 1. One run"),
            mo.hstack([_wealth, _activity]),
            mo.md(
                f"Per-step growth: total **{100 * run_growth['total']:.2f}%**, "
                f"median **{100 * run_growth['median']:.2f}%**, "
                f"poorest **{100 * run_growth['poorest']:.2f}%**. "
                f"{_n_innov} successful innovations over {params['T']} steps."
            ),
        ]
    )


@app.cell
def _(mo):
    run_sweep = mo.ui.run_button(label="Run α sweep")
    sweep_seeds = mo.ui.slider(1, 10, value=4, label="Seeds to average")
    sweep_points = mo.ui.slider(8, 40, value=24, label="α grid points")
    mo.vstack(
        [
            mo.md(r"""
    ## 2. Is there a best α?

    Sweep $\alpha$ from 0.5 to 2, holding every other parameter at its slider
    value, and average over several random seeds. Three lines show long-run
    growth of **total**, **median** and **poorest** wealth. A fourth, dashed,
    reruns total growth with the incentive switched off ($\mu = 0$), so you
    can see how much of the benefit of $\alpha$ comes from motivation alone.

    The right-hand chart shows how concentrated power ends up.
    """),
            mo.hstack([sweep_points, sweep_seeds, run_sweep], justify="start"),
        ]
    )
    return run_sweep, sweep_points, sweep_seeds


@app.cell
def _(
    alt,
    eff_actors,
    effort_fn,
    growth_rates,
    mo,
    np,
    params,
    pl,
    run_sweep,
    simulate,
    sweep_points,
    sweep_seeds,
):
    mo.stop(not run_sweep.value, mo.md("_Press **Run α sweep** to compute (a few seconds; slower in the browser)._"))
    _alphas = np.linspace(0.5, 2.0, sweep_points.value)
    _p_off = {**params, "mu": 0.0}
    _rows = []
    for _a in _alphas:
        _g = {"total": [], "median": [], "poorest": [], "off": [], "spread": []}
        for _sd in range(sweep_seeds.value):
            _R = simulate(params, effort_fn, alpha=float(_a), seed=params["seed"] + _sd)["R"]
            _gr = growth_rates(_R)
            for _k in ("total", "median", "poorest"):
                _g[_k].append(_gr[_k])
            _g["spread"].append(eff_actors(_R[-1]) / params["N"])
            _R_off = simulate(_p_off, effort_fn, alpha=float(_a), seed=params["seed"] + _sd)["R"]
            _g["off"].append(growth_rates(_R_off)["total"])
        _rows.append({"alpha": float(_a), **{_k: float(np.mean(_v)) for _k, _v in _g.items()}})
    _df = pl.DataFrame(_rows)
    _names = {
        "total": "total",
        "median": "median actor",
        "poorest": "poorest actor",
        "off": "total, incentive off (μ = 0)",
    }
    _long = (
        _df.select(["alpha", *_names])
        .unpivot(index="alpha", variable_name="key", value_name="growth")
        .with_columns(series=pl.col("key").replace(_names), growth_pct=pl.col("growth") * 100)
    )
    _growth_chart = (
        alt.Chart(_long)
        .mark_line(point=True)
        .encode(
            x=alt.X("alpha:Q", title="returns to power α"),
            y=alt.Y("growth_pct:Q", title="growth per step (%)"),
            color=alt.Color(
                "series:N", title=None, sort=list(_names.values()), legend=alt.Legend(orient="top", columns=2, labelLimit=220)
            ),
            strokeDash=alt.condition(alt.datum.key == "off", alt.value([5, 3]), alt.value([1, 0])),
            tooltip=["series", alt.Tooltip("alpha:Q", format=".2f"), alt.Tooltip("growth_pct:Q", format=".3f")],
        )
        .properties(width=420, height=280, title="Long-run growth vs α")
    )
    _zero = alt.Chart().mark_rule(color="gray").encode(y=alt.datum(0))
    _now = alt.Chart().mark_rule(strokeDash=[4, 4], color="gray").encode(x=alt.datum(params["alpha"]))
    _spread_chart = (
        alt.Chart(_df)
        .mark_line(point=True, color="#4c78a8")
        .encode(
            x=alt.X("alpha:Q", title="returns to power α"),
            y=alt.Y("spread:Q", title="effective actors / N at end", scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("alpha:Q", format=".2f"), alt.Tooltip("spread:Q", format=".2f")],
        )
        .properties(width=420, height=280, title="How spread out power ends up")
    )
    _best_total = _df.sort("total", descending=True).row(0, named=True)
    _best_poor = _df.sort("poorest", descending=True).row(0, named=True)
    mo.vstack(
        [
            mo.hstack([_growth_chart + _zero + _now, _spread_chart + _now]),
            mo.md(
                f"Total growth peaks at **α ≈ {_best_total['alpha']:.2f}** "
                f"({100 * _best_total['total']:.2f}% per step). "
                f"The poorest actor does best at **α ≈ {_best_poor['alpha']:.2f}** "
                f"({100 * _best_poor['poorest']:.2f}% per step). "
                "Where the two differ, growth and fairness pull apart."
            ),
        ]
    )


@app.cell
def _(mo):
    land_psi = mo.ui.slider(0.0, 0.02, step=0.001, value=0.005, label="Ground rent ψ (share of produced wealth per step)")
    land_theta = mo.ui.slider(0.0, 1.0, step=0.05, value=0.0, label="Land value tax θ")
    land_i = mo.ui.slider(0.005, 0.1, step=0.005, value=0.02, label="Discount rate i")
    land_m = mo.ui.slider(0.0, 0.1, step=0.005, value=0.02, label="Land turnover m")
    mo.vstack(
        [
            mo.md(r"""
    ## 3. Land: wealth you can't make more of

    Innovation can grow produced wealth without limit, but some assets are
    **fixed in supply**. Land is the classic case: when the economy grows,
    more land can't be made, so the extra demand goes entirely into its price.
    Ricardo saw that landowners collect rising rent just because the economy
    around them grows; Henry George argued that much of the gain from progress
    ends up capitalised into land values, and proposed taxing land rather than
    labour. Fred Hirsch generalised the idea to *positional goods*, whose value
    comes from scarcity relative to others.

    This section adds one unit of land, first owned in proportion to starting
    wealth. Each step:

    - **Everyone needs land.** Each actor uses an equal plot $1/N$ and pays
      ground rent for it. Total ground rent is a fixed share $\psi$ of produced
      wealth, $G = \psi R$, so rent **rises as the economy grows**. Each actor
      pays $G/N$ (capped at half their cash). Owners collect it in proportion
      to their holdings $h_i$. Net for actor $i$: about $G\,(h_i - \tfrac1N)$.
      Landlords gain, tenants pay.
    - **Land value tax.** A fraction $\theta$ of the rent is taxed and shared
      equally, so the net transfer shrinks to about $(1-\theta)\,G\,(h_i - \tfrac1N)$.
    - **Price.** Land is valued as capitalised after-tax rent:
      $\;P = (1-\theta)\,\psi R / i$. As $R$ grows, so does $P$.
    - **Market.** A fraction $m$ of all land changes hands each step. Everyone
      sells in proportion to their holdings; buyers bid in proportion to
      their influence, $(\text{net worth})^{\alpha}$, spending at most half
      their cash. With $\alpha > 1$ the rich bid land away from everyone else.
    - **Net worth** is produced wealth plus land at market price,
      $r_i + h_i P$, and influence now depends on net worth. Land is a
      **store of power**: it counts towards influence, but pushback and
      redistribution only reach produced wealth.

    Land creates no new goods: every unit of ground rent one actor receives,
    another pays. So compare **produced wealth** (what people can actually
    consume) with **net worth** (which includes land's paper value).
    """),
            mo.hstack([land_psi, land_theta], justify="start"),
            mo.hstack([land_i, land_m], justify="start"),
        ]
    )
    return land_i, land_m, land_psi, land_theta


@app.cell
def _(land_i, land_m, land_psi, land_theta):
    land = dict(psi=land_psi.value, theta=land_theta.value, i=land_i.value, m=land_m.value)
    return (land,)


@app.cell
def _(alt, effort_fn, land, mo, np, params, pl, run, simulate):
    mo.stop(land["psi"] <= 0, mo.md("_Set ground rent ψ above 0 to switch land on._"))
    _on = simulate(params, effort_fn, land=land)
    _off_R = run["R"]
    _R, _H, _P, _NW = _on["R"], _on["H"], _on["P"], _on["NW"]
    _t = np.arange(_R.shape[0])
    _wealth = pl.concat(
        [
            pl.DataFrame({"t": _t, "w": np.median(_off_R, 1) / np.median(_off_R[0]), "series": "median, no land"}),
            pl.DataFrame({"t": _t, "w": np.median(_R, 1) / np.median(_R[0]), "series": "median, with land"}),
            pl.DataFrame({"t": _t, "w": _off_R.min(1) / _off_R[0].min(), "series": "poorest, no land"}),
            pl.DataFrame({"t": _t, "w": _R.min(1) / _R[0].min(), "series": "poorest, with land"}),
        ]
    )
    _order = ["median, no land", "median, with land", "poorest, no land", "poorest, with land"]
    _wchart = (
        alt.Chart(_wealth)
        .mark_line()
        .encode(
            x=alt.X("t:Q", title="time"),
            y=alt.Y("w:Q", title="produced wealth relative to t = 0", scale=alt.Scale(type="log")),
            color=alt.Color(
                "series:N",
                title=None,
                sort=_order,
                scale=alt.Scale(domain=_order, range=["#4c78a8", "#4c78a8", "#e45756", "#e45756"]),
                legend=alt.Legend(orient="top", columns=2, labelLimit=200),
            ),
            strokeDash=alt.StrokeDash(
                "series:N", sort=_order, scale=alt.Scale(domain=_order, range=[[4, 3], [1, 0], [4, 3], [1, 0]]), legend=None
            ),
            tooltip=["series", "t", alt.Tooltip("w:Q", format=".2f")],
        )
        .properties(width=420, height=260, title="Produced wealth: dashed = no land, solid = with land")
    )
    _land_val = _H * _P[:, None]
    _landdf = pl.DataFrame(
        {
            "t": _t,
            "land share of net worth": _land_val.sum(1) / _NW.sum(1),
            "largest landowner's share of land": _H.max(1),
            "effective landowners / N": 1.0 / (_H**2).sum(1) / params["N"],
        }
    ).unpivot(index="t", variable_name="measure", value_name="value")
    _lchart = (
        alt.Chart(_landdf)
        .mark_line()
        .encode(
            x=alt.X("t:Q", title="time"),
            y=alt.Y("value:Q", title="fraction", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("measure:N", title=None, legend=alt.Legend(orient="top", direction="vertical", labelLimit=260)),
            tooltip=["measure", "t", alt.Tooltip("value:Q", format=".3f")],
        )
        .properties(width=420, height=260, title="Who owns the land, and how much it's worth")
    )
    _rent_total = _on["G"].sum()
    _new_total = _on["V"].sum()
    _tenants = int((_H[-1] < 1.0 / params["N"]).sum())
    mo.vstack(
        [
            mo.hstack([_wchart, _lchart]),
            mo.md(
                f"Land price rose **{_P[-1] / _P[0]:.1f}×** over the run while the land itself never changed. "
                f"Total ground rent paid: **{_rent_total:.1f}**, against **{_new_total:.1f}** of new wealth created by innovation. "
                f"At the end, **{_tenants} of {params['N']}** actors own less than an equal plot and are net payers of rent; "
                f"land is **{100 * _land_val[-1].sum() / _NW[-1].sum():.0f}%** of all net worth."
            ),
        ]
    )


@app.cell
def _(mo):
    run_land = mo.ui.run_button(label="Compare across seeds")
    land_seeds = mo.ui.slider(2, 12, value=6, label="Seeds to average")
    mo.vstack(
        [
            mo.md(r"""
    ### Averaged comparison

    One run is noisy. This averages over several seeds and compares three
    economies at the current settings: **no land**, **land with no tax**, and
    **land with the land value tax** set by the θ slider. Growth figures are
    per step, for *produced* wealth, so land's paper value doesn't count.
    """),
            mo.hstack([land_seeds, run_land], justify="start"),
        ]
    )
    return land_seeds, run_land


@app.cell
def _(
    effort_fn,
    growth_rates,
    land,
    land_seeds,
    mo,
    np,
    params,
    pl,
    run_land,
    simulate,
):
    mo.stop(not run_land.value, mo.md("_Press **Compare across seeds** to compute._"))
    _cases = {
        "no land": None,
        "land, no tax (θ = 0)": {**land, "theta": 0.0},
        f"land, tax θ = {land['theta']:.2f}": land,
    }
    _rows = []
    for _name, _ld in _cases.items():
        _acc = []
        for _sd in range(land_seeds.value):
            _o = simulate(params, effort_fn, seed=params["seed"] + _sd, land=_ld)
            _g = growth_rates(_o["R"])
            if _ld is None or _ld["psi"] <= 0:
                _ls, _el, _top = 0.0, float("nan"), float("nan")
            else:
                _lv = (_o["H"][-1] * _o["P"][-1]).sum()
                _ls = _lv / _o["NW"][-1].sum()
                _el = 1.0 / (_o["H"][-1] ** 2).sum() / params["N"]
                _top = _o["H"][-1].max()
            _acc.append([_g["total"], _g["median"], _g["poorest"], _ls, _el, _top])
        _m = np.array(_acc, dtype=float).mean(axis=0)
        _rows.append(
            {
                "economy": _name,
                "total growth %": round(100 * _m[0], 3),
                "median growth %": round(100 * _m[1], 3),
                "poorest growth %": round(100 * _m[2], 3),
                "land share of net worth": round(_m[3], 3),
                "effective landowners / N": None if np.isnan(_m[4]) else round(_m[4], 3),
                "largest landowner's share": None if np.isnan(_m[5]) else round(_m[5], 3),
            }
        )
    mo.ui.table(pl.DataFrame(_rows), selection=None)


@app.cell
def _(mo):
    mo.md(r"""
    ## Things to try

    - **The inverted U.** With the defaults, run the sweep. Total growth rises
      with $\alpha$ as effort rises, then collapses once one actor takes over:
      discouraged challengers stop trying and the complacent leader coasts.
      Median and poorest wealth can turn *negative* past the tipping point,
      even while the leader is getting richer.
    - **How much is motivation?** Compare the solid total line with the dashed
      "incentive off" line. With $\mu = 0$, higher $\alpha$ only concentrates,
      so growth falls steadily. The gap between the two lines is the case for
      returns to power.
    - **Accountability moves the optimum.** Set $\kappa = 0$ and rerun: the
      collapse comes much earlier, and the best $\alpha$ falls to around 1 or below. Raise
      $\kappa$ and the economy can tolerate stronger incentives before tipping.
      In this model, checks on power are what make high returns to power safe.
    - **Incumbent blocking.** Raise $b$. Blocking flattens the peak: the
      leader suppresses the challengers whose innovations would have grown
      the pie.
    - **Spillover.** With high $\phi$, innovators keep little, so in reality
      effort would fall. The fixed rule ignores that, which is one reason
      to build the best-response rule next.

    - **The cost of risk.** Set $q = 0.5$ and $k = 0.1$ and rerun the sweep.
      Growth roughly halves and the benefit of high $\alpha$ shrinks. The poorest
      suffer most: higher $\alpha$ pushes everyone to try harder, failures cost
      the same for rich and poor, and the poor run out of cash to try at all.
      Now set $k = 0.3$: with $qJ < k$ every attempt loses money on average,
      and the fixed rule makes things *worse* the more it motivates. That is the
      case for the best-response rule.
    - **Land and the poorest.** In section 3, raise ground rent ψ and watch
      the poorest actor's produced wealth fall behind its no-land twin: tenants
      pay rent that grows with the economy, to landlords who did nothing new.
    - **Land as a store of power.** Set $\alpha = 1.5$ and run the land
      comparison. Land concentrates (fewer effective landowners), because the
      rich outbid everyone and pushback can't reach land. Median growth drops.
    - **Henry George's remedy.** Raise the land value tax θ and rerun. Land
      prices fall (rent is capitalised after tax), land's share of net worth
      shrinks, and the median and poorest recover, with no tax on innovation.

    ## Next: the best-response rule

    The fixed rule says effort rises with $\alpha$ by assumption. A
    best-response rule would derive it: each actor estimates the expected
    reward of innovating, which depends on $\alpha$ (how much of the new
    wealth turns into influence), $\phi$ (how much leaks to others), $b$
    (the chance of being blocked) and its own position, then innovates when
    that exceeds a cost. It slots into the `EFFORT_RULES` cell with the same
    signature and will appear in the dropdown.
    """)


if __name__ == "__main__":
    app.run()
