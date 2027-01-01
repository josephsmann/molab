# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "altair>=6.0",
#     "marimo>=0.26.0",
#     "numpy>=2.0",
#     "wigglystuff>=0.6.2",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Factor analysis in three diagrams

    Under each diagram are questions that it can help you answer, from basic to subtle.
    Write your own answer, then use the diagram to test it. Once you've written something, an answer
    to compare with opens, and so does the next question.

    ## 1. One factor, and the noise it can't explain

    One hidden factor drives every variable with the same strength, the **loading**.
    The **gap** is the top eigenvalue minus the squared loadings added up.
    """)


@app.cell(hide_code=True)
def _(
    WidgetFlow,
    all_eigenvalues,
    correlation_matrix,
    each_variable,
    from_factor,
    from_noise,
    gap,
    loading,
    squared_loadings,
    variables,
):
    # No arrows are written here: from_widgets reads them off marimo's own
    # dataflow graph, so the picture can't disagree with the code.
    WidgetFlow.from_widgets(
        [
            loading,
            variables,
            each_variable,
            squared_loadings,
            from_factor,
            from_noise,
            correlation_matrix,
            all_eigenvalues,
            gap,
        ],
        direction="right",
        labels=[
            (each_variable, "factor + noise = 1"),
            (squared_loadings, "squared loadings"),
            (from_factor, "from the factor"),
            (from_noise, "from the noise"),
            (correlation_matrix, "sum = correlations"),
            (all_eigenvalues, "eigenvalues (dashed = 1)"),
            (gap, "top − total"),
        ],
    )


@app.cell(hide_code=True)
def _(answers_1, ask, questions_1):
    ask(questions_1, answers_1, first=1)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. More than one factor

    The same six variables, now split evenly between the factors.
    The gap now takes one top eigenvalue per factor, minus all the squared loadings.
    """)


@app.cell(hide_code=True)
def _(
    WidgetFlow,
    factors,
    many_correlation_matrix,
    many_eigenvalues_chart,
    many_from_factors,
    many_from_noise,
    many_gap,
    many_loading,
    many_loading_matrix,
    many_squared_loadings,
):
    WidgetFlow.from_widgets(
        [
            factors,
            many_loading,
            many_loading_matrix,
            many_squared_loadings,
            many_from_factors,
            many_from_noise,
            many_correlation_matrix,
            many_eigenvalues_chart,
            many_gap,
        ],
        direction="right",
        labels=[
            (many_loading_matrix, "loading matrix"),
            (many_squared_loadings, "squared loadings"),
            (many_from_factors, "from the factors"),
            (many_from_noise, "from the noise"),
            (many_correlation_matrix, "sum = correlations"),
            (many_eigenvalues_chart, "eigenvalues (dashed = 1)"),
            (many_gap, f"top {factors.value} − total"),
        ],
    )


@app.cell(hide_code=True)
def _(answers_2, ask, questions_2):
    ask(questions_2, answers_2, first=7)


@app.cell(hide_code=True)
def _(mo, reset):
    mo.md(rf"""
    ## 3. A loading of its own for every variable

    Drag a number sideways, or double-click to type one. A variable's squared loadings can't add up
    to more than 1, so a row that goes over is scaled back.

    {reset}
    """)


@app.cell(hide_code=True)
def _(
    WidgetFlow,
    own_correlation_matrix,
    own_each_variable,
    own_eigenvalues_chart,
    own_from_factors,
    own_from_noise,
    own_gap,
    own_loadings,
    own_squared_loadings,
    too_big,
):
    WidgetFlow.from_widgets(
        [
            own_loadings,
            own_each_variable,
            own_squared_loadings,
            own_from_factors,
            own_from_noise,
            own_correlation_matrix,
            own_eigenvalues_chart,
            own_gap,
        ],
        direction="right",
        labels=[
            (own_loadings, "loading matrix: edit me"),
            (own_each_variable, f"{too_big} scaled to fit 1" if too_big else "factors + noise = 1"),
            (own_squared_loadings, "squared loadings"),
            (own_from_factors, "from the factors"),
            (own_from_noise, "from the noise"),
            (own_correlation_matrix, "sum = correlations"),
            (own_eigenvalues_chart, "eigenvalues (dashed = 1)"),
            (own_gap, "top 2 − total"),
        ],
    )


@app.cell(hide_code=True)
def _(answers_3, ask, questions_3):
    ask(questions_3, answers_3, first=9)


@app.cell(hide_code=True)
def _(
    answers_1,
    answers_2,
    answers_3,
    mo,
    questions_1,
    questions_2,
    questions_3,
):
    # Nothing typed here is saved with the notebook, so offer a copy to keep.
    _pairs = zip(
        questions_1 + questions_2 + questions_3,
        answers_1.value + answers_2.value + answers_3.value,
    )
    _text = "\n\n".join(
        f"{i}. {q['ask']}\n\n   {a.strip() or '(no answer yet)'}"
        for i, (q, a) in enumerate(_pairs, start=1)
    )
    mo.hstack(
        [
            mo.md("Your answers disappear when you close the page."),
            mo.download(_text.encode(), filename="factor-answers.md", label="Download my answers"),
        ],
        justify="start",
        align="center",
    )


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import numpy as np
    from wigglystuff import WidgetFlow

    return WidgetFlow, alt, mo, np


@app.cell
def _(mo):
    loading = mo.ui.slider(0, 1, step=0.05, value=0.7, label="loading", show_value=True)
    return (loading,)


@app.cell
def _(mo):
    variables = mo.ui.slider(2, 10, step=1, value=6, label="variables", show_value=True)
    return (variables,)


@app.cell
def _(loading, np, variables, variance_bars):
    # Variables are standardized, so each has variance 1. The factor explains
    # loading² of it. Noise is whatever is left, so it has no slider of its own.
    loadings = np.full(variables.value, loading.value)
    noise = 1 - loadings**2
    each_variable = variance_bars({"factor": loadings**2, "noise": noise})
    return each_variable, loadings, noise


@app.cell
def _(SHARED, heatmap, loadings, np):
    shared_matrix = np.outer(loadings, loadings)
    from_factor = heatmap(shared_matrix, SHARED)
    return from_factor, shared_matrix


@app.cell
def _(NOISE, heatmap, noise, np):
    noise_matrix = np.diag(noise)
    from_noise = heatmap(noise_matrix, NOISE)
    return from_noise, noise_matrix


@app.cell
def _(BOTH, heatmap, noise_matrix, shared_matrix):
    correlation = shared_matrix + noise_matrix
    correlation_matrix = heatmap(correlation, BOTH)
    return correlation, correlation_matrix


@app.cell
def _(correlation, eigenvalue_bars, np):
    eigenvalues = np.linalg.eigvalsh(correlation)[::-1]
    all_eigenvalues = eigenvalue_bars(eigenvalues)
    return all_eigenvalues, eigenvalues


@app.cell
def _(loadings, mo):
    explained = (loadings**2).sum()
    squared_loadings = mo.stat(f"{explained:.2f}", label="total")
    return explained, squared_loadings


@app.cell
def _(eigenvalues, explained, mo):
    gap = mo.stat(f"{eigenvalues[0] - explained:z.2f}", label="gap")
    return (gap,)


@app.cell
def _(mo):
    factors = mo.ui.slider(1, 3, step=1, value=2, label="factors", show_value=True)
    return (factors,)


@app.cell
def _(mo):
    many_loading = mo.ui.slider(0, 1, step=0.05, value=0.7, label="loading", show_value=True)
    return (many_loading,)


@app.cell
def _(SHARED, factors, heatmap, many_loading, np):
    # Six rows (variables), one column per factor. Each variable loads on one factor.
    _owner = np.repeat(np.arange(factors.value), 6 // factors.value)
    many_loadings = many_loading.value * np.eye(factors.value)[_owner]
    many_loading_matrix = heatmap(many_loadings, SHARED, col="F")
    return many_loading_matrix, many_loadings


@app.cell
def _(SHARED, heatmap, many_loadings):
    many_shared = many_loadings @ many_loadings.T
    many_from_factors = heatmap(many_shared, SHARED)
    return many_from_factors, many_shared


@app.cell
def _(NOISE, heatmap, many_loadings, np):
    many_noise = np.diag(1 - (many_loadings**2).sum(axis=1))
    many_from_noise = heatmap(many_noise, NOISE)
    return many_from_noise, many_noise


@app.cell
def _(BOTH, heatmap, many_noise, many_shared):
    many_correlation = many_shared + many_noise
    many_correlation_matrix = heatmap(many_correlation, BOTH)
    return many_correlation, many_correlation_matrix


@app.cell
def _(eigenvalue_bars, many_correlation, np):
    many_eigenvalues = np.linalg.eigvalsh(many_correlation)[::-1]
    many_eigenvalues_chart = eigenvalue_bars(many_eigenvalues)
    return many_eigenvalues, many_eigenvalues_chart


@app.cell
def _(many_loadings, mo):
    many_explained = (many_loadings**2).sum()
    many_squared_loadings = mo.stat(f"{many_explained:.2f}", label="total")
    return many_explained, many_squared_loadings


@app.cell
def _(factors, many_eigenvalues, many_explained, mo):
    many_top = many_eigenvalues[: factors.value].sum()
    many_gap = mo.stat(f"{many_top - many_explained:z.2f}", label="gap")
    return (many_gap,)


@app.cell
def _(mo):
    reset = mo.ui.button(value=0, on_click=lambda n: n + 1, label="Reset the table")
    return (reset,)


@app.cell
def _(mo, reset):
    reset  # each press runs this cell again, which restores the table
    own_loadings = mo.ui.matrix(
        [[0.9, 0], [0.7, 0], [0.5, 0], [0, 0.8], [0, 0.6], [0, 0.4]],
        min_value=-1,
        max_value=1,
        step=0.05,
        precision=2,
        row_labels=[f"x{i}" for i in range(1, 7)],
        column_labels=["F1", "F2"],
    )
    return (own_loadings,)


@app.cell
def _(np, own_loadings, variance_bars):
    # A variable has only 1 of variance to give. If its squared loadings add up
    # to more than that, its row is scaled back until they fit, with no noise left.
    _asked = np.array(own_loadings.value, dtype=float)
    _size = (_asked**2).sum(axis=1)
    too_big = ", ".join(f"x{i + 1}" for i in np.flatnonzero(_size > 1 + 1e-9))
    own_used = _asked / np.sqrt(np.maximum(_size, 1))[:, None]
    own_noise = (1 - (own_used**2).sum(axis=1)).clip(0)
    own_each_variable = variance_bars(
        {"F1": own_used[:, 0] ** 2, "F2": own_used[:, 1] ** 2, "noise": own_noise}
    )
    return own_each_variable, own_noise, own_used, too_big


@app.cell
def _(SHARED, heatmap, own_used):
    own_shared = own_used @ own_used.T
    own_from_factors = heatmap(own_shared, SHARED)
    return own_from_factors, own_shared


@app.cell
def _(NOISE, heatmap, np, own_noise):
    own_noise_matrix = np.diag(own_noise)
    own_from_noise = heatmap(own_noise_matrix, NOISE)
    return own_from_noise, own_noise_matrix


@app.cell
def _(BOTH, heatmap, own_noise_matrix, own_shared):
    own_correlation = own_shared + own_noise_matrix
    own_correlation_matrix = heatmap(own_correlation, BOTH)
    return own_correlation, own_correlation_matrix


@app.cell
def _(eigenvalue_bars, np, own_correlation):
    own_eigenvalues = np.linalg.eigvalsh(own_correlation)[::-1]
    own_eigenvalues_chart = eigenvalue_bars(own_eigenvalues)
    return own_eigenvalues, own_eigenvalues_chart


@app.cell
def _(mo, own_used):
    own_explained = (own_used**2).sum()
    own_squared_loadings = mo.stat(f"{own_explained:.2f}", label="total")
    return own_explained, own_squared_loadings


@app.cell
def _(mo, own_eigenvalues, own_explained):
    own_gap = mo.stat(f"{own_eigenvalues[:2].sum() - own_explained:z.2f}", label="gap")
    return (own_gap,)


@app.cell(hide_code=True)
def _():
    # Spoilers below: this cell holds the answers.
    questions_1 = [
        {
            "level": "Remember",
            "ask": "At a loading of 0.7, how much of a variable's variance comes from the factor?",
            "test": "Read the blue part of a bar. Then try a loading of 0.5 and find the pattern.",
            "answer": "0.49, which is 0.7 squared. The loading is the correlation between the variable and the factor, and its square is the share of variance that they have in common. At 0.5 the share is 0.25.",
        },
        {
            "level": "Understand",
            "ask": "Two variables each have a loading of 0.7. Why is the correlation between them 0.49 and not 0.7?",
            "test": "Look at any cell off the diagonal of the correlation matrix, and follow the arrows back to see what it's made of.",
            "answer": "They are connected only through the factor. Each is tied to it at 0.7, so the tie between them is 0.7 times 0.7. In general, the correlation is the product of the two loadings.",
        },
        {
            "level": "Understand",
            "ask": "Why does noise show up only on the diagonal?",
            "test": "Compare the blue matrix with the orange one, at a few different loadings.",
            "answer": "Each variable's noise is its own, unrelated to any other variable's, so it can't make two variables move together. That leaves the cells off the diagonal as evidence of the factor alone.",
        },
        {
            "level": "Understand",
            "ask": "At a loading of 0, what is every eigenvalue, and why does that make 1 a natural cutoff?",
            "test": "Drag the loading to 0. Then change the number of variables and add up the eigenvalues.",
            "answer": "They are all 1. Eigenvalues share out the total variance, and each variable brings 1. With no factor, no eigenvalue gets more than one variable's worth, so an eigenvalue above 1 means that some variables are moving together.",
        },
        {
            "level": "Apply",
            "ask": "What will the gap be at a loading of 0.9? Work it out before you drag.",
            "test": "Drag the loading to 0.9. Then find the other boxes that show the same number.",
            "answer": "0.19, which is 1 - 0.9 squared. That is also the noise on the diagonal and every small eigenvalue. Equal noise lifts every eigenvalue by the same amount, the top one included, and the gap is that lift.",
        },
        {
            "level": "Analyze",
            "ask": "Keep the loading at 0.7 and go from 2 variables to 10. What happens to the top eigenvalue and to the gap, and why is that good news for finding a factor?",
            "test": "Move the variables slider slowly, and compare the top eigenvalue, the total and the gap.",
            "answer": "The top eigenvalue climbs from 1.49 to 5.41, but the gap stays at 0.51. Every added variable brings more of the factor, while noise counts once. So noise falls from about a third of the top eigenvalue to under a tenth.",
        },
    ]
    return (questions_1,)


@app.cell(hide_code=True)
def _():
    # Spoilers below: this cell holds the answers.
    questions_2 = [
        {
            "level": "Analyze",
            "ask": "At a loading of 0.7, the squared loadings add up to 2.94 with one factor, two or three. So what does change when you add factors?",
            "test": "Move the factors slider and watch the blue matrix and the eigenvalues. Watch the gap too.",
            "answer": "Each variable still shares 0.49 of its variance, but with fewer partners. The one big block splits into smaller ones with zeros between them, and one large eigenvalue becomes several smaller ones, one per factor. The gap grows by 0.51 per factor, because noise now lifts each of those top eigenvalues.",
        },
        {
            "level": "Evaluate",
            "ask": "With three factors, drag the loading down to 0.2. The \"above 1\" rule still counts three. Would you trust it on a real survey of 200 people?",
            "test": "Look at how far apart the third and fourth eigenvalues are. Then think about what this diagram leaves out.",
            "answer": "I wouldn't. The eigenvalues are 1.04 and 0.96, and these are exact correlations. Correlations measured on a sample wobble. With 200 people and six unrelated variables, the top eigenvalue is typically about 1.2 by luck alone, so the rule finds factors that aren't there.",
        },
    ]
    return (questions_2,)


@app.cell(hide_code=True)
def _():
    # Spoilers below: this cell holds the answers.
    questions_3 = [
        {
            "level": "Analyze",
            "ask": "Halve the gap, since it covers two factors. Why doesn't that match any of the noise values on the diagonal?",
            "test": "Use the table as it opens, and compare half the gap with the orange diagonal. Then do the same in the second diagram, with two factors.",
            "answer": "In the second diagram it does match, because every variable has the same noise. Here the noise is uneven, from 0.19 for x1 to 0.84 for x6, so it no longer lifts every eigenvalue equally. Each top eigenvalue picks up a blend of the noise in its own variables. The blend leans toward the ones with strong loadings, which have the least noise.",
        },
        {
            "level": "Analyze",
            "ask": "Set F2's loadings on x5 and x6 to 0, so that F2 drives only x4. Can the eigenvalues still see F2?",
            "test": "Reset the table first. Make the two edits and count the eigenvalues above 1. Then change x4's loading and see whether any eigenvalue moves.",
            "answer": "No. x4 now shares nothing with any other variable, so it gives an eigenvalue of exactly 1 whatever its loading is. A factor that drives one variable looks just like noise, which is why people want at least three variables for each factor.",
        },
        {
            "level": "Analyze",
            "ask": "Give all six variables the same pair of loadings, 0.6 and 0.6. The table has two factors. How many do the eigenvalues see?",
            "test": "Type the values, then count the eigenvalues above 1 and look at the pattern in the blue matrix.",
            "answer": "One. Every variable responds to F1 and F2 in the same proportion, so only their combination ever shows. One factor with a loading of about 0.85, the square root of 0.72, gives the same correlations. What tells factors apart is variables that respond to them differently.",
        },
        {
            "level": "Create",
            "ask": "Find a second loading table that gives exactly the same correlation matrix as the first. What does that say about the factors that you find in real data?",
            "test": "Reset the table and note a few of the correlations. Three edits are enough.",
            "answer": "Flip the sign of every F2 loading, or swap the two columns. Turning both factors by any angle works too. The data fixes the correlations but not the table, so choosing a rotation is our decision, made so that the factors are easy to name.",
        },
    ]
    return (questions_3,)


@app.cell(hide_code=True)
def _(boxes, questions_1):
    answers_1 = boxes(questions_1)
    return (answers_1,)


@app.cell(hide_code=True)
def _(boxes, questions_2):
    answers_2 = boxes(questions_2)
    return (answers_2,)


@app.cell(hide_code=True)
def _(boxes, questions_3):
    answers_3 = boxes(questions_3)
    return (answers_3,)


@app.cell(hide_code=True)
def _(mo):
    def boxes(questions):
        return mo.ui.array(
            [
                mo.ui.text_area(
                    placeholder="Your answer, then click outside the box", rows=2, full_width=True
                )
                for _ in questions
            ]
        )

    def ask(questions, answers, first):
        # Show every answered question and the next one, so that a later
        # question can't give away an earlier answer.
        done = [bool(a.strip()) for a in answers.value]
        shown = next((i + 1 for i, d in enumerate(done) if not d), len(done))
        left = len(questions) - shown
        locked = mo.md("This opens once you've written your own answer above.")
        cards = [
            mo.vstack(
                [
                    mo.md(f"**{i}. {q['ask']}** <small>({q['level']})</small>"),
                    box,
                    mo.accordion(
                        {
                            "How to test it": mo.md(q["test"]),
                            "An answer to compare with": mo.md(q["answer"])
                            if written.strip()
                            else locked,
                        },
                        multiple=True,
                    ),
                ]
            )
            for i, (q, box, written) in enumerate(
                zip(questions, answers, answers.value), start=first
            )
        ]
        more = [mo.md(f"*{left} more after this one.*")] if left else []
        return mo.vstack(cards[:shown] + more, gap=2)

    return ask, boxes


@app.cell(hide_code=True)
def _(alt):
    # How the boxes are drawn. Nothing below affects the numbers.
    SHARED, SECOND, NOISE, BOTH = "#257de0", "#00b894", "#f47230", "#9887ef"
    BELOW_ZERO = "#ec4647"
    part_colors = {"factor": SHARED, "F1": SHARED, "F2": SECOND, "noise": NOISE}
    no_menu = {"embedOptions": {"actions": False}}

    def variance_bars(parts):
        rows = [
            {"variable": f"x{i + 1}", "part": part, "order": k, "variance": float(v)}
            for k, (part, values) in enumerate(parts.items())
            for i, v in enumerate(values)
        ]
        return (
            alt.Chart(alt.Data(values=rows), width=140, height=120, usermeta=no_menu)
            .mark_bar()
            .encode(
                x=alt.X("variable:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("variance:Q", title=None, scale=alt.Scale(domain=[0, 1])),
                color=alt.Color(
                    "part:N",
                    scale=alt.Scale(domain=list(parts), range=[part_colors[p] for p in parts]),
                    legend=alt.Legend(title=None, orient="top"),
                ),
                order="order:Q",
                tooltip=["variable:N", "part:N", alt.Tooltip("variance:Q", format=".4f")],
            )
        )

    def heatmap(matrix, color, col="x"):
        n, m = matrix.shape
        rows = [
            {"row": f"x{i + 1}", "col": f"{col}{j + 1}", "value": float(matrix[i, j])}
            for i in range(n)
            for j in range(m)
        ]
        base = alt.Chart(alt.Data(values=rows), width=135 if m == n else 32 * m, height=135).encode(
            x=alt.X("col:N", sort=None, title=None, axis=alt.Axis(labelAngle=0, orient="top")),
            y=alt.Y("row:N", sort=None, title=None),
            tooltip=["row:N", "col:N", alt.Tooltip("value:Q", format=".4f")],
        )
        shade = alt.Scale(
            domain=[-1, 0, 1], range=[BELOW_ZERO, "#ffffff", color], interpolate="rgb"
        )
        cells = base.mark_rect().encode(color=alt.Color("value:Q", scale=shade, legend=None))
        numbers = base.mark_text(color="#191919", fontSize=min(10 if matrix.min() >= 0 else 8.5, 64 / n)).encode(
            text=alt.Text("value:Q", format=".2f")
        )
        # past 7 variables the numbers are too small to read; hover instead
        chart = cells + numbers if n <= 7 else alt.layer(cells)
        return chart.properties(usermeta=no_menu)

    def eigenvalue_bars(values):
        n = len(values)
        rows = [{"rank": i + 1, "eigenvalue": float(v)} for i, v in enumerate(values)]
        base = alt.Chart(alt.Data(values=rows), width=110, height=135).encode(
            y=alt.Y("rank:O", title=None),
            tooltip=["rank:O", alt.Tooltip("eigenvalue:Q", format=".4f")],
        )
        bars = base.mark_bar(color=BOTH).encode(
            x=alt.X("eigenvalue:Q", title=None, scale=alt.Scale(domain=[0, n]))
        )
        numbers = base.mark_text(align="left", color="gray").encode(
            x=alt.value(116), text=alt.Text("eigenvalue:Q", format=".2f")
        )
        one = alt.Chart().mark_rule(strokeDash=[4, 3], color="gray").encode(x=alt.datum(1))
        return (bars + numbers + one).properties(usermeta=no_menu)

    return BOTH, NOISE, SHARED, eigenvalue_bars, heatmap, variance_bars


@app.cell(hide_code=True)
def _(mo):
    # Tighter spacing, so the diagram fits a laptop screen.
    mo.Html("<style>.wf.wf { --wf-layer-gap: 28px }</style>")


if __name__ == "__main__":
    app.run()
