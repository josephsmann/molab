# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "altair",
#     "polars",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import altair as alt
    import polars as pl

    return alt, mo, pl


@app.cell
def _(mo):
    mo.md(r"""
    # CAPM and APT, hands on

    Companion to the WorldQuant series guide (Honchar, part 2). Both models answer the
    same question: **what return should a stock earn for the risk it carries?**
    If the market pays more or less than that, there is a mispricing, which is where
    his "alpha lives in the violated assumptions" idea comes from.

    - **CAPM** (Capital Asset Pricing Model) says one thing matters: how much the stock moves with the whole market (its *beta*).
    - **APT** (Arbitrage Pricing Theory) says several things can matter: each stock has its own exposures to several risk factors.

    The factor names, exposures and premiums below are my illustrations, not numbers from the articles.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. CAPM (Capital Asset Pricing Model): one risk, one line

    $$E[R] = r_f + \beta \,(R_m - r_f)$$

    - $r_f$: return on a risk-free asset such as a short government bill.
    - $R_m$: the expected return of the whole market, for example a broad stock index.
    - $R_m - r_f$: the extra return the whole market pays over the risk-free rate (the *market premium*).
    - $\beta$: how strongly the stock moves with the market. Beta 1 means it moves with it; 2 means twice as hard.

    Move the sliders. The straight line is the **Security Market Line**: CAPM says every stock should sit on it.
    The *observed return* slider lets you place a stock off the line to see what a mispricing looks like.
    """)


@app.cell
def _(mo):
    capm_rf = mo.ui.slider(0.0, 8.0, step=0.25, value=3.0, label=r"Risk-free rate $r_f$ (% / yr)", show_value=True)
    capm_rm = mo.ui.slider(4.0, 16.0, step=0.25, value=9.0, label=r"Expected market return $R_m$ (% / yr)", show_value=True)
    capm_beta = mo.ui.slider(0.0, 2.5, step=0.05, value=1.4, label=r"Stock beta $\beta$", show_value=True)
    capm_obs = mo.ui.slider(0.0, 20.0, step=0.25, value=11.0, label="Observed average return (% / yr)", show_value=True)
    mo.vstack([capm_rf, capm_rm, capm_beta, capm_obs])
    return capm_beta, capm_obs, capm_rf, capm_rm


@app.cell
def _(alt, capm_beta, capm_obs, capm_rf, capm_rm, mo, pl):
    _rf = capm_rf.value
    _rm = capm_rm.value
    _b = capm_beta.value
    _obs = capm_obs.value
    _fair = _rf + _b * (_rm - _rf)
    _gap = _obs - _fair

    _line = pl.DataFrame({"beta": [0.0, 2.5], "ret": [_rf, _rf + 2.5 * (_rm - _rf)]})
    _examples = pl.DataFrame(
        {
            "name": ["Utility", "Whole market", "Airline"],
            "beta": [0.6, 1.0, 1.5],
        }
    ).with_columns((_rf + pl.col("beta") * (_rm - _rf)).alias("ret"))
    _stock = pl.DataFrame(
        {"beta": [_b], "fair": [_fair], "obs": [_obs], "label": ["Your stock"]}
    )

    # fixed axes so the chart does not rescale when a slider moves;
    # anything outside the range is clipped at the edge of the plot
    _y = alt.Y("ret:Q", title="Return (% / yr)", scale=alt.Scale(domain=[-4, 30], nice=False))
    _x = alt.X("beta:Q", title="Beta", scale=alt.Scale(domain=[0, 2.5], nice=False))

    _sml = alt.Chart(_line).mark_line(strokeWidth=3, clip=True).encode(x=_x, y=_y)
    _ex_pts = alt.Chart(_examples).mark_circle(size=90, color="gray").encode(
        x=_x, y=_y, tooltip=["name", "beta", "ret"]
    )
    _ex_txt = alt.Chart(_examples).mark_text(dy=-12, color="gray").encode(x=_x, y=_y, text="name")
    _ys = alt.Scale(domain=[-4, 30], nice=False)
    _xs = alt.Scale(domain=[0, 2.5], nice=False)
    _gap_rule = alt.Chart(_stock).mark_rule(strokeDash=[4, 3], color="crimson", clip=True).encode(
        x=alt.X("beta:Q", scale=_xs), y=alt.Y("fair:Q", scale=_ys), y2="obs:Q"
    )
    _fair_pt = alt.Chart(_stock).mark_point(size=120, color="black", filled=False, clip=True).encode(
        x=alt.X("beta:Q", scale=_xs), y=alt.Y("fair:Q", scale=_ys), tooltip=["label", "beta", "fair"]
    )
    _obs_pt = alt.Chart(_stock).mark_circle(size=140, color="crimson", clip=True).encode(
        x=alt.X("beta:Q", scale=_xs), y=alt.Y("obs:Q", scale=_ys), tooltip=["label", "beta", "obs"]
    )
    _chart = (_sml + _ex_pts + _ex_txt + _gap_rule + _fair_pt + _obs_pt).properties(width=560, height=340)

    if abs(_gap) < 0.25:
        _verdict = "Your stock sits on the line: CAPM says it is fairly priced."
    elif _gap > 0:
        _verdict = (
            f"It earns **{_gap:.2f} points more** than CAPM predicts. "
            "That is a positive *alpha*. If this were true of low-beta stocks in general, it is the "
            "'betting against beta' pattern Honchar's graph marks as confirmed."
        )
    else:
        _verdict = f"It earns **{abs(_gap):.2f} points less** than CAPM predicts: a negative alpha."

    mo.vstack(
        [
            mo.md(
                f"**CAPM fair return** = {_rf:.2f} + {_b:.2f} × ({_rm:.2f} − {_rf:.2f}) = **{_fair:.2f}%**. "
                f"Observed: {_obs:.2f}%. {_verdict}"
            ),
            _chart,
            mo.md(
                "Open circle = what CAPM predicts; red dot = observed; red dashed line = alpha (the gap). "
                "Gray dots are example stocks sitting on the line."
            ),
        ]
    )


@app.cell
def _(mo):
    mo.md(r"""
    **Try this:** set beta to 0.4 and observed return to about 7. A low-beta stock earning more than the line
    allows is the *betting-against-beta* anomaly. CAPM would say that is impossible, which is why the series
    treats it as evidence that one of CAPM's assumptions (investors are rational and risk averse, markets clear) is breaking.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. APT (Arbitrage Pricing Theory): several risks, each with a price

    $$E[R] = r_f + \beta_{oil}\lambda_{oil} + \beta_{rates}\lambda_{rates} + \beta_{growth}\lambda_{growth}$$

    - Each **factor** is a source of risk everyone faces (here: oil prices, interest rates, economic growth).
    - $\beta_i$ is a stock's **exposure** to factor $i$. A positive number here means the stock does badly when that risk hits.
    - $\lambda_i$ is the **price of that risk**: the extra return the market pays per unit of exposure.

    APT's "arbitrage" part: two stocks with identical exposures must have the same expected return,
    or traders would buy the cheap one and sell the expensive one until they match.
    """)


@app.cell
def _(mo):
    apt_lam_oil = mo.ui.slider(-1.0, 4.0, step=0.1, value=1.0, label=r"Price of oil risk $\lambda_{oil}$ (% per unit)", show_value=True)
    apt_lam_rate = mo.ui.slider(-1.0, 4.0, step=0.1, value=1.5, label=r"Price of interest-rate risk $\lambda_{rates}$", show_value=True)
    apt_lam_growth = mo.ui.slider(-1.0, 4.0, step=0.1, value=2.5, label=r"Price of growth risk $\lambda_{growth}$", show_value=True)
    mo.vstack([mo.md("**Step 1. Set what the market pays for each risk**"), apt_lam_oil, apt_lam_rate, apt_lam_growth])
    return apt_lam_growth, apt_lam_oil, apt_lam_rate


@app.cell
def _(mo):
    # illustrative exposures: (oil, rates, growth); positive = hurt by that risk
    PRESETS = {
        "Airline": (1.2, 0.5, 1.0),
        "Utility": (0.2, 1.2, 0.3),
        "Luxury retailer": (0.3, 0.5, 1.4),
        "Custom (use sliders below)": None,
    }
    apt_preset = mo.ui.dropdown(options=PRESETS, value="Airline", label="Step 2. Pick a stock")
    apt_b_oil = mo.ui.slider(-1.0, 3.0, step=0.1, value=1.0, label=r"Custom exposure to oil $\beta_{oil}$", show_value=True)
    apt_b_rate = mo.ui.slider(-1.0, 3.0, step=0.1, value=1.0, label=r"Custom exposure to rates $\beta_{rates}$", show_value=True)
    apt_b_growth = mo.ui.slider(-1.0, 3.0, step=0.1, value=1.0, label=r"Custom exposure to growth $\beta_{growth}$", show_value=True)
    apt_quoted = mo.ui.slider(0.0, 12.0, step=0.1, value=7.0, label="Step 3. Return the market currently implies (% / yr)", show_value=True)
    mo.vstack([apt_preset, apt_b_oil, apt_b_rate, apt_b_growth, apt_quoted])
    return PRESETS, apt_b_growth, apt_b_oil, apt_b_rate, apt_preset, apt_quoted


@app.cell
def _(
    PRESETS,
    alt,
    apt_b_growth,
    apt_b_oil,
    apt_b_rate,
    apt_lam_growth,
    apt_lam_oil,
    apt_lam_rate,
    apt_preset,
    apt_quoted,
    capm_rf,
    mo,
    pl,
):
    _rf = capm_rf.value
    _lams = (apt_lam_oil.value, apt_lam_rate.value, apt_lam_growth.value)
    _name = next(k for k, v in PRESETS.items() if v == apt_preset.value)
    if apt_preset.value is None:
        _exp = (apt_b_oil.value, apt_b_rate.value, apt_b_growth.value)
    else:
        _exp = apt_preset.value

    _contrib = [_exp[i] * _lams[i] for i in range(3)]
    _fair = _rf + sum(_contrib)
    _quoted = apt_quoted.value
    _gap = _quoted - _fair

    _parts = pl.DataFrame(
        {
            "part": ["Risk-free", "Oil", "Rates", "Growth", "APT total"],
            "value": [_rf, _contrib[0], _contrib[1], _contrib[2], _fair],
            "kind": ["base", "factor", "factor", "factor", "total"],
        }
    )
    _chart = (
        alt.Chart(_parts)
        .mark_bar()
        .encode(
            x=alt.X("part:N", sort=["Risk-free", "Oil", "Rates", "Growth", "APT total"], title=None),
            y=alt.Y("value:Q", title="Contribution to expected return (% / yr)", scale=alt.Scale(domain=[-10, 30], nice=False, clamp=True)),
            color=alt.Color("kind:N", legend=None),
            tooltip=["part", alt.Tooltip("value:Q", format=".2f")],
        )
        .properties(width=520, height=300)
    )

    if abs(_gap) < 0.25:
        _verdict = "The market return matches the APT fair return: no arbitrage gap."
    elif _gap > 0:
        _verdict = (
            f"The market implies **{_gap:.2f} points more** than APT says these exposures deserve. "
            "The stock looks cheap (its price is low, so its expected return is high). "
            "Arbitrageurs would buy it and sell a stock with the same exposures, pushing the gap toward zero."
        )
    else:
        _verdict = (
            f"The market implies **{abs(_gap):.2f} points less** than APT says these exposures deserve. "
            "The stock looks expensive; arbitrageurs would sell it against a cheaper twin."
        )

    mo.vstack(
        [
            mo.md(
                f"**{_name}** with exposures oil {_exp[0]:.1f}, rates {_exp[1]:.1f}, growth {_exp[2]:.1f} "
                f"has an APT fair return of **{_fair:.2f}%** "
                f"(= {_rf:.2f} risk-free + {_contrib[0]:.2f} + {_contrib[1]:.2f} + {_contrib[2]:.2f}). "
                f"Market-implied: {_quoted:.2f}%. {_verdict}"
            ),
            _chart,
            mo.md(f"The risk-free rate comes from the slider in section 1 ({_rf:.2f}%)."),
        ]
    )


@app.cell
def _(PRESETS, apt_lam_growth, apt_lam_oil, apt_lam_rate, capm_rf, mo, pl):
    _lams = (apt_lam_oil.value, apt_lam_rate.value, apt_lam_growth.value)
    _rows = []
    for _k, _v in PRESETS.items():
        if _v is not None:
            _rows.append(
                {
                    "stock": _k,
                    "oil": _v[0],
                    "rates": _v[1],
                    "growth": _v[2],
                    "APT fair return (%)": round(capm_rf.value + sum(_v[i] * _lams[i] for i in range(3)), 2),
                }
            )
    mo.vstack(
        [
            mo.md("**Same prices of risk, three different stocks.** Different exposures give different fair returns:"),
            mo.ui.table(pl.DataFrame(_rows), selection=None),
        ]
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. How the two connect

    CAPM is APT with a single factor, the market. Set both oil and rates exposures to 0 using Custom,
    set growth exposure to a beta, and set the growth price to the market premium ($R_m - r_f$ in section 1):
    the APT formula collapses to the CAPM line.

    Where the series fits in: both models assume prices are fixed by *risk*. Honchar's graph looks for
    stocks whose returns differ from what any of these models allow, and asks who is on the other side of the trade
    and why they cannot fix it. Part 2 of his series lists APT and CAPM among the seven grand theories.
    """)


if __name__ == "__main__":
    app.run()
