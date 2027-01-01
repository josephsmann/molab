# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "altair>=6.0",
#     "marimo>=0.26.0",
#     "numpy>=2.0",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Recovering a swing from noisy dots

    An upper arm and a forearm swing for two seconds. All we get is a recording: 60 frames,
    each with a noisy dot for the elbow and one for the hand.
    **Which motion most likely made those dots?**

    We made the recording ourselves, so here, unlike in real life, we can check the answer.
    Each part adds one idea and asks you to predict before you look.
    """)


@app.cell(hide_code=True)
def _(small):
    small


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. One frame: guess the pose, compare the picture

    Two angles are all there is to know about the arm. Going **forward**, from angles to dots, is easy:
    """)


@app.cell
def _(np):
    UPPER, FORE = 30.0, 25.0  # segment lengths in cm, known and fixed

    def place(angles):
        """Angles (shoulder, elbow) in radians -> where the elbow and hand are, in cm."""
        shoulder, elbow = angles[..., 0], angles[..., 1]
        ex, ey = UPPER * np.cos(shoulder), UPPER * np.sin(shoulder)
        hx = ex + FORE * np.cos(shoulder + elbow)
        hy = ey + FORE * np.sin(shoulder + elbow)
        return np.stack([ex, ey, hx, hy], axis=-1)

    return FORE, UPPER, place


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Going **backward**, from dots to angles, is done by guessing: pose the arm, see how far it
    misses the dots, and improve. Be the computer for a minute, and make the miss as small as you can.
    """)


@app.cell(hide_code=True)
def _(mo, my_elbow, my_shoulder):
    mo.hstack([my_shoulder, my_elbow], justify="start", gap=2, wrap=True)


@app.cell(hide_code=True, expand_output=True)
def _(arm_chart, elbow_hidden, mo, my_miss, my_pose, one_frame, place):
    mo.hstack(
        [
            arm_chart([("your guess", place(my_pose))], dots=one_frame, hide_elbow=elbow_hidden.value),
            mo.stat(f"{my_miss:.1f} cm", label="typical miss"),
        ],
        justify="start",
        align="center",
        wrap=True,
    )


@app.cell
def _(elbow_hidden, miss_of, my_elbow, my_shoulder, np, one_frame):
    my_pose = np.radians([my_shoulder.value, my_elbow.value])
    my_miss = miss_of(my_pose, one_frame, elbow_hidden.value)
    return my_miss, my_pose


@app.cell
def _(np, place):
    def miss_of(pose, dots, hide_elbow):
        """Typical distance between the posed arm and the dots, in cm."""
        gap = place(pose) - dots
        if hide_elbow:
            gap = gap[..., 2:]
        return np.sqrt(2 * (gap**2).mean(axis=-1))

    return (miss_of,)


@app.cell(hide_code=True)
def _(guess_1):
    guess_1


@app.cell(hide_code=True)
def _(elbow_hidden, guess_1, mo):
    mo.stop(guess_1.value is None, mo.md("*Pick an answer to open the map.*"))
    mo.vstack(
        [
            mo.md(
                "The map tries every pose at once. Darker means a smaller miss, and the ring is your guess. "
                "Look at it, then hide the elbow."
            ),
            elbow_hidden,
        ]
    )


@app.cell(hide_code=True, expand_output=True)
def _(elbow_hidden, guess_1, miss_map, mo, my_pose, one_frame):
    mo.stop(guess_1.value is None)
    miss_map(my_pose, one_frame, elbow_hidden.value)


@app.cell(hide_code=True)
def _(answer, guess_1):
    answer(
        guess_1,
        """
        **Two.** With both dots there is one dark spot. Hide the elbow and a second one appears, with the
        elbow bent the other way. The dots can't choose between them. Something else has to: here, that an elbow
        doesn't bend backward, so everything below zero on the map is out.
        """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The whole recording: two things to weigh

    Fit each frame alone and the arm jitters, because each answer copies its frame's noise.
    So we add a second belief: **joints don't change speed abruptly**. The best motion is the one with
    the lowest total cost:

    $$\begin{aligned} \text{cost} = \;& \sum_{\text{dots}} \left(\frac{\text{miss}}{\text{noise}}\right)^2 \\ &+ \sum_{\text{joints, frames}} \left(\frac{\text{acceleration}}{\text{expected acceleration}}\right)^2 \end{aligned}$$

    All 60 frames are solved together, 120 angles at once:
    """)


@app.cell
def _(DT, first_guess, np, place, slopes):
    def fit_recording(dots, noise, accel, doubt=False):
        """The motion with the lowest cost over the whole recording."""
        n = len(dots)
        angles = first_guess(dots)

        # bend @ angles = each joint's acceleration at each frame, divided by the expected one
        second_difference = np.diff(np.eye(n), 2, axis=0) / DT**2
        bend = np.kron(second_difference, np.eye(2)) / accel

        for _ in range(200):
            # the motion's side of the scales
            pull = -bend.T @ bend @ angles.ravel()
            stiffness = bend.T @ bend
            # the dots' side: how each frame's miss would shrink if its angles turned a little
            for t in np.flatnonzero(np.isfinite(dots[:, 0])):
                miss = (dots[t] - place(angles[t])) / noise
                turn = slopes(angles[t]) / noise
                trust = np.ones(4)
                if doubt:  # a dot that misses by far more than the noise counts for less
                    far = np.hypot(miss[[0, 2]], miss[[1, 3]]) / 3
                    trust = np.repeat(1 / (1 + far**2), 2)
                here = slice(2 * t, 2 * t + 2)
                pull[here] += turn.T @ (trust * miss)
                stiffness[here, here] += turn.T @ (trust[:, None] * turn)
            step = np.linalg.solve(stiffness, pull)
            angles = angles + step.reshape(n, 2)
            if abs(step).max() < 1e-7:
                break
        return angles

    return (fit_recording,)


@app.cell
def _(np, place):
    def slopes(pose):
        """How far elbow x, y and hand x, y move per radian of each joint (4 by 2)."""
        ex, ey, hx, hy = place(pose)
        return np.array([[-ey, 0], [ex, 0], [-hy, ey - hy], [hx, hx - ex]])

    def first_guess(dots):
        """Read the angles straight off the dots, and draw a line across missing frames."""
        seen = np.isfinite(dots[:, 0])
        ex, ey, hx, hy = dots[seen].T
        near = lambda angle, middle: (angle - middle + np.pi) % (2 * np.pi) - np.pi + middle
        shoulder = near(np.arctan2(ey, ex), np.radians(-60))
        elbow = near(np.arctan2(hy - ey, hx - ex) - shoulder, np.radians(70))
        frames = np.arange(len(dots))
        return np.stack([np.interp(frames, frames[seen], a) for a in (shoulder, elbow)], axis=1)

    return first_guess, slopes


@app.cell(hide_code=True)
def _(guess_2):
    guess_2


@app.cell(hide_code=True)
def _(accel, frame, guess_2, mo, noise, take, trust_hint):
    mo.stop(guess_2.value is None, mo.md("*Pick an answer to open the recording.*"))
    mo.vstack([mo.hstack([noise, take], justify="start", gap=2, wrap=True), accel, trust_hint, frame])


@app.cell(hide_code=True, expand_output=True)
def _(
    alone,
    angle_chart,
    arm_chart,
    dots,
    frame,
    guess_2,
    mo,
    place,
    truth,
    whole,
):
    mo.stop(guess_2.value is None)
    mo.hstack(
        [
            arm_chart(
                [("truth", place(truth[frame.value])), ("whole fit", place(whole[frame.value]))],
                dots=dots[frame.value],
                all_dots=dots,
                paths=[("truth", place(truth)), ("whole fit", place(whole))],
            ),
            angle_chart([("truth", truth), ("each frame alone", alone), ("whole fit", whole)], at=frame.value),
        ],
        justify="start",
        wrap=True,
    )


@app.cell(hide_code=True, expand_output=True)
def _(accel, alone, dots, error, guess_2, mo, np, place, tradeoff_chart, whole):
    mo.stop(guess_2.value is None)
    mo.hstack(
        [
            tradeoff_chart(accel.value),
            mo.vstack(
                [
                    mo.stat(f"{error(alone):.1f}°", label="each frame alone, error"),
                    mo.stat(f"{error(whole):.1f}°", label="whole fit, error"),
                    mo.stat(
                        f"{np.sqrt(2 * np.mean((place(whole) - dots) ** 2)):.1f} cm",
                        label="whole fit, typical miss from the dots",
                    ),
                ]
            ),
        ],
        justify="start",
        align="center",
        wrap=True,
    )


@app.cell(hide_code=True)
def _(answer, guess_2):
    answer(
        guess_2,
        """
        **It falls, then rises.** On the right, the fit believes the dots and copies their noise. On the left, it believes
        in smoothness and irons out the swing itself. The best spot is in between. It barely moves when you change
        the noise, because the cost already divides every miss by the noise. What sets it is how sharply the arm really turns.

        Notice the other number: the miss from the dots only ever shrinks as you go right. So a close match to the
        dots can't tell you that the motion is right. On a real recording you can't draw this curve, because there is no truth to draw it from.
        """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The Kalman filter: the same two beliefs, one frame at a time

    The filter never sees the whole recording. At each frame it **predicts** the pose from the last one,
    then **corrects** it with the new dots, and how far it goes depends on which of the two it is surer of.
    That suits live use, where later frames don't exist yet.

    The **smoother** then walks back from the end and lets each frame learn from the ones after it.
    """)


@app.cell
def _(DT, first_guess, np, place, slopes):
    def kalman(dots, noise, accel, around=None):
        """Filter forward, then smooth backward. Returns both motions, and the filter's own doubt."""
        # state = shoulder, elbow, and the speed of each
        one, zero = np.eye(2), np.zeros((2, 2))
        move = np.block([[one, DT * one], [zero, one]])  # angle += speed * DT
        push = accel * np.vstack([DT**2 * one, DT * one])  # an unknown acceleration
        state = np.r_[first_guess(dots)[0], 0, 0]
        unsure = np.diag([10.0, 10, 100, 100]) ** 2  # at the start, we know next to nothing

        states, unsures, predicted = [], [], []
        for t in range(len(dots)):
            if t > 0:  # predict: coast on, and grow less sure
                state = move @ state
                unsure = move @ unsure @ move.T + push @ push.T
            predicted.append((state, unsure))
            if np.isfinite(dots[t, 0]):  # correct: go part of the way to the dots
                pose = state[:2] if around is None else around[t]
                turn = np.hstack([slopes(pose), np.zeros((4, 2))])
                expected = place(pose) + slopes(pose) @ (state[:2] - pose)
                gain = unsure @ turn.T @ np.linalg.inv(turn @ unsure @ turn.T + noise**2 * np.eye(4))
                state = state + gain @ (dots[t] - expected)
                unsure = unsure - gain @ turn @ unsure
            states.append(state)
            unsures.append(unsure)

        smooth = [states[-1]]
        for t in reversed(range(len(dots) - 1)):  # smooth: pass later news back
            next_state, next_unsure = predicted[t + 1]
            back = unsures[t] @ move.T @ np.linalg.inv(next_unsure)
            smooth.insert(0, states[t] + back @ (smooth[0] - next_state))

        doubt = np.sqrt([np.diag(u)[:2] for u in unsures])
        return np.array(states)[:, :2], np.array(smooth)[:, :2], doubt

    return (kalman,)


@app.cell(hide_code=True)
def _(guess_3):
    guess_3


@app.cell(hide_code=True)
def _(accel, guess_3, mo, noise, passes, take, trust_hint):
    mo.stop(guess_3.value is None, mo.md("*Pick an answer to open the comparison.*"))
    mo.vstack([mo.hstack([noise, take], justify="start", gap=2, wrap=True), accel, trust_hint, passes])


@app.cell
def _(accel, dots, kalman, noise, passes):
    filtered, smoothed, _ = kalman(dots, noise.value, accel.value)
    for _i in range(passes.value - 1):
        # dots curve as the joints turn, and the filter treats that curve as a straight line.
        # Each new pass draws the line around the last answer, where it is a better match.
        _, smoothed, _ = kalman(dots, noise.value, accel.value, around=smoothed)
    return filtered, smoothed


@app.cell(hide_code=True, expand_output=True)
def _(
    alone,
    angle_chart,
    error,
    filtered,
    guess_3,
    mo,
    np,
    smoothed,
    truth,
    whole,
):
    mo.stop(guess_3.value is None)
    mo.hstack(
        [
            angle_chart([("truth", truth), ("filter", filtered), ("whole fit", whole), ("smoother", smoothed)]),
            mo.vstack(
                [
                    mo.stat(f"{error(alone):.2f}°", label="each frame alone, error"),
                    mo.stat(f"{error(filtered):.2f}°", label="filter, error"),
                    mo.stat(f"{error(smoothed):.2f}°", label="smoother, error"),
                    mo.stat(f"{error(whole):.2f}°", label="whole fit, error"),
                    mo.stat(
                        f"{np.degrees(abs(smoothed - whole)).max():.2f}°",
                        label="biggest difference, smoother and whole fit",
                    ),
                ]
            ),
        ],
        justify="start",
        align="center",
        wrap=True,
    )


@app.cell(hide_code=True)
def _(answer, guess_3):
    answer(
        guess_3,
        """
        **They tie, once the smoother has had a few passes.** Raise the passes and watch the last number
        drop to almost nothing. Both weigh the same two beliefs over the same dots, so there is one best motion for
        both to find. The smoother is just an economical way to get there.

        The filter usually comes out worse than both, and its error shows where the arm changes speed: it learns about
        each turn only after it happens. That is the price of answering live, and with a recording you don't have to pay it.
        """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. When the tracker fails

    So far the noise was fair: small, and different in every frame. Real trackers also fail for a stretch.
    Either the dots vanish, or, when the hand is hidden, the tracker makes one up near the chest.
    The noise, the recording and the trust are still the ones you set above.
    """)


@app.cell(hide_code=True)
def _(guess_4):
    guess_4


@app.cell(hide_code=True)
def _(doubt, guess_4, length, mo, trouble):
    mo.stop(guess_4.value is None, mo.md("*Pick an answer to open the recording.*"))
    mo.vstack([trouble, length, doubt])


@app.cell
def _(
    CHEST,
    accel,
    dots,
    doubt,
    fit_recording,
    kalman,
    length,
    noise,
    np,
    take,
    trouble,
):
    bad = slice(14, 14 + length.value)
    bad_dots = dots.copy()
    if trouble.value == "both dots missing":
        bad_dots[bad] = np.nan
    else:
        bad_dots[bad, 2:] = CHEST + np.random.default_rng(take.value + 1000).normal(
            0, noise.value, (length.value, 2)
        )
    bad_filtered, _, bad_unsure = kalman(bad_dots, noise.value, accel.value)
    bad_whole = fit_recording(bad_dots, noise.value, accel.value, doubt=doubt.value)
    return bad, bad_dots, bad_filtered, bad_unsure, bad_whole


@app.cell(hide_code=True, expand_output=True)
def _(
    angle_chart,
    bad,
    bad_filtered,
    bad_unsure,
    bad_whole,
    error,
    guess_4,
    mo,
    truth,
):
    mo.stop(guess_4.value is None)
    mo.hstack(
        [
            angle_chart(
                [("truth", truth), ("filter", bad_filtered), ("whole fit", bad_whole)],
                shade=bad,
                band=(bad_filtered, bad_unsure),
            ),
            mo.vstack(
                [
                    mo.md("**Error inside the shaded stretch**"),
                    mo.stat(f"{error(bad_filtered, bad):.0f}°", label="filter"),
                    mo.stat(f"{error(bad_whole, bad):.0f}°", label="whole fit"),
                    mo.md("The orange band is how sure the filter says it is (two standard deviations)."),
                ]
            ),
        ],
        justify="start",
        align="center",
        wrap=True,
    )


@app.cell(hide_code=True)
def _(answer, guess_4):
    answer(
        guess_4,
        """
        **The wrong dot, by far.** With dots missing, the whole fit bridges the gap from both sides. The filter has only
        the near side, so it coasts off, but its band widens: it knows that it's lost. With a wrong dot the elbow is
        dragged away in both, and the band stays narrow: the filter is wrong and sure of it.

        Now turn on the doubt. At 4 frames it mostly rescues the whole fit. Lengthen the stretch until it stops working.
        Doubt can spot a dot that disagrees with its neighbors, but once enough wrong dots agree with each other,
        they look like the truth.
        """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. What changes at full size

    Fitting a whole player from video with a physics model is part 2 at full size: guess a motion, predict what the
    camera would see, and lower one total cost over many frames together. Like part 4, it can doubt what misses badly.
    It needs no Kalman filter. But four things differ:

    | | Here | A whole player, from video |
    |:---|:---|:---|
    | **What is seen** | A dot that says "I'm the hand" | Mostly outlines, from one camera. Joint positions from a pose model are one more clue that may be wrong |
    | **How many answers** | One, as long as both dots show | Often several, like part 1 with the elbow hidden. So it tries many poses and keeps the motion with the lowest cost |
    | **What makes motion believable** | Joints don't change speed abruptly | Physics: the floor's push has to explain how the body moves, and large joint forces cost more |
    | **Size** | 2 angles, flat | A whole body, in 3D |

    The first two rows matter most. Here the answer is never in doubt, only blurred. There, the lowest cost
    can belong to the wrong pose, such as a racquet tilted toward the camera instead of away.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    Below is the plumbing: the swing itself, the sliders and the charts. None of it is needed to follow the ideas.
    """)


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import numpy as np

    return alt, mo, np


@app.cell
def _(np, place):
    DT, FRAMES = 1 / 30, 60
    CHEST = np.array([8.0, -15.0])  # where a tracker puts a hand that it can't see

    # the true swing: back, through, and follow through
    _u = np.linspace(0, 1, FRAMES)
    _ramp = lambda middle, width: 1 / (1 + np.exp(-(_u - middle) / width))
    truth = np.radians(
        np.stack(
            [
                -100 - 55 * _ramp(0.22, 0.05) + 150 * _ramp(0.52, 0.045),
                30 + 75 * _ramp(0.25, 0.05) - 85 * _ramp(0.58, 0.035) + 60 * _ramp(0.8, 0.05),
            ],
            axis=1,
        )
    )

    def record(noise, take):
        """The dots a camera would report: the true positions plus noise."""
        return place(truth) + np.random.default_rng(take).normal(0, noise, (FRAMES, 4))

    def error(motion, frames=slice(None)):
        """Typical error of the joint angles against the truth, in degrees."""
        return np.degrees(np.sqrt(np.mean((motion - truth)[frames] ** 2)))

    return CHEST, DT, error, record, truth


@app.cell
def _(accel, fit_recording, noise, record, take):
    dots = record(noise.value, take.value)
    whole = fit_recording(dots, noise.value, accel.value)
    alone = fit_recording(dots, noise.value, 1e6)  # any motion allowed, so only the dots count
    return alone, dots, whole


@app.cell
def _(record):
    one_frame = record(3.0, 5)[33]
    return (one_frame,)


@app.cell(hide_code=True)
def _(mo):
    my_shoulder = mo.ui.slider(-180, 90, step=1, value=-120, label="shoulder", show_value=True)
    my_elbow = mo.ui.slider(-150, 150, step=1, value=20, label="elbow", show_value=True)
    elbow_hidden = mo.ui.checkbox(label="hide the elbow's dot")
    small = mo.ui.checkbox(label="small charts, for a phone")
    return elbow_hidden, my_elbow, my_shoulder, small


@app.cell(hide_code=True)
def _(mo):
    noise = mo.ui.slider(1, 6, step=0.5, value=3, label="noise in the dots, cm", show_value=True)
    take = mo.ui.slider(1, 50, step=1, value=1, label="recording number", show_value=True)
    return noise, take


@app.cell(hide_code=True)
def _(mo):
    ACCELS = [3, 5, 10, 20, 30, 50, 100, 200, 300]
    accel = mo.ui.slider(
        steps=ACCELS,
        value=30,
        label="expected acceleration, rad/s²",
        show_value=True,
    )
    frame = mo.ui.slider(0, 59, step=1, value=28, label="frame", show_value=True)
    passes = mo.ui.slider(1, 8, step=1, value=1, label="passes of the smoother", show_value=True)
    trust_hint = mo.md("<small>Left trusts the smooth motion, right trusts the dots.</small>")
    return ACCELS, accel, frame, passes, trust_hint


@app.cell(hide_code=True)
def _(mo):
    trouble = mo.ui.radio(
        ["both dots missing", "hand's dot near the chest"], value="both dots missing", inline=True, label="trouble"
    )
    length = mo.ui.slider(2, 16, step=1, value=6, label="for how many frames", show_value=True)
    doubt = mo.ui.checkbox(label="whole fit doubts dots that miss badly")
    return doubt, length, trouble


@app.cell(hide_code=True)
def _(mo):
    guess_1 = mo.ui.radio(
        ["one", "two", "endlessly many"],
        label="**Predict:** if only the hand's dot is seen, how many poses put the hand right on it?",
    )
    guess_2 = mo.ui.radio(
        ["it keeps falling", "it falls, then rises", "it keeps rising"],
        label="**Predict:** as you trust the smooth motion more and more, what happens to the error against the truth?",
    )
    guess_3 = mo.ui.radio(
        ["the filter", "the smoother", "the whole-recording fit", "the smoother and the whole fit tie"],
        label="**Predict:** which comes closest to the truth?",
    )
    guess_4 = mo.ui.radio(
        ["the missing dots", "the wrong dot", "about the same"],
        label="**Predict:** for six frames, either both dots vanish or the hand's dot is wrong. Which does more harm?",
    )
    return guess_1, guess_2, guess_3, guess_4


@app.cell(hide_code=True)
def _(mo):
    def answer(guess, text):
        """An answer to compare with, offered only after a prediction."""
        import textwrap

        mo.stop(guess.value is None)
        return mo.accordion({f"You said: {guess.value}. Compare with mine": mo.md(textwrap.dedent(text))})

    return (answer,)


@app.cell(hide_code=True)
def _(ACCELS, alt, error, fit_recording, fit_width, no_menu, noise, record, take):
    # the whole fit's error at every setting of the slider
    _dots = record(noise.value, take.value)
    _rows = [{"accel": a, "error": float(error(fit_recording(_dots, noise.value, a)))} for a in ACCELS]

    def tradeoff_chart(now):
        base = alt.Chart(alt.Data(values=_rows), width=fit_width(380), height=170).encode(
            x=alt.X(
                "accel:Q",
                scale=alt.Scale(type="log", domain=[3, 300]),
                axis=alt.Axis(values=ACCELS, grid=False),
                title="expected acceleration, rad/s²",
            ),
            y=alt.Y("error:Q", title="whole fit's error, degrees", scale=alt.Scale(zero=True)),
            tooltip=["accel:Q", alt.Tooltip("error:Q", format=".2f")],
        )
        here = base.transform_filter(alt.datum.accel == now).mark_point(
            size=160, filled=True, color="#257de0", opacity=1
        )
        return (base.mark_line(color="#257de0", strokeWidth=2, point={"size": 40, "color": "#257de0"}) + here).properties(
            usermeta=no_menu
        )

    return (tradeoff_chart,)


@app.cell(hide_code=True)
def _(FORE, UPPER, alt, miss_of, np, small):
    COLORS = {
        "truth": "#a0a0a0",
        "your guess": "#257de0",
        "whole fit": "#257de0",
        "filter": "#f47230",
        "smoother": "#00b894",
        "each frame alone": "#808080",
    }
    no_menu = {"embedOptions": {"actions": False}}

    def fit_width(wide):
        return 205 if small.value else wide

    def legend(names):
        return alt.Color(
            "who:N",
            scale=alt.Scale(domain=names, range=[COLORS[n] for n in names]),
            legend=alt.Legend(title=None, orient="top", symbolType="stroke", symbolStrokeWidth=4, symbolOpacity=1, labelLimit=0, columns=2 if small.value else 0),
        )

    def arm_chart(arms, dots, all_dots=None, paths=(), hide_elbow=False):
        """The arm in the plane: poses as thick lines, the hand's path as thin ones, dots as circles."""
        reach = UPPER + FORE + 7
        x = alt.X("x:Q", scale=alt.Scale(domain=[-reach, reach]), title="cm", axis=alt.Axis(grid=False, tickCount=5))
        y = alt.Y("y:Q", scale=alt.Scale(domain=[-reach, reach]), title=None, axis=alt.Axis(grid=False, tickCount=5))
        names = [name for name, _ in arms]
        layers = []
        if all_dots is not None:
            rows = [{"x": float(d[2]), "y": float(d[3])} for d in all_dots]
            layers.append(alt.Chart(alt.Data(values=rows)).mark_circle(size=18, color="#808080", opacity=0.6).encode(x, y))
        for name, motion in paths:
            rows = [{"x": float(p[2]), "y": float(p[3]), "t": t, "who": name} for t, p in enumerate(motion)]
            layers.append(
                alt.Chart(alt.Data(values=rows))
                .mark_line(strokeWidth=4 if name == "truth" else 1.5, opacity=0.5 if name == "truth" else 1)
                .encode(x, y, order="t:Q", color=legend(names))
            )
        for name, p in arms:
            rows = [
                {"x": float(a), "y": float(b), "t": t, "who": name}
                for t, (a, b) in enumerate([(0, 0), (p[0], p[1]), (p[2], p[3])])
            ]
            layers.append(
                alt.Chart(alt.Data(values=rows))
                .mark_line(
                    strokeWidth=10 if name == "truth" else 4, strokeCap="round", strokeJoin="round",
                    opacity=0.6 if name == "truth" else 1,
                )
                .encode(x, y, order="t:Q", color=legend(names))
            )
        rows = [
            {"x": float(dots[0]), "y": float(dots[1]), "dot": "elbow's dot"},
            {"x": float(dots[2]), "y": float(dots[3]), "dot": "hand's dot"},
        ][hide_elbow:]
        seen = alt.Chart(alt.Data(values=rows)).encode(x, y, tooltip=["dot:N"])
        layers.append(seen.mark_point(size=130, strokeWidth=2.5, color="#808080"))
        layers.append(seen.mark_text(dx=12, align="left", color="gray").encode(text="dot:N"))
        return alt.layer(*layers).properties(width=fit_width(330), height=fit_width(330), usermeta=no_menu)

    def angle_chart(motions, at=None, shade=None, band=None):
        """Shoulder and elbow angle over time, one line per method."""
        names = [name for name, _ in motions]
        x = alt.X("frame:Q", title="frame", scale=alt.Scale(domain=[0, 59]), axis=alt.Axis(grid=False))
        panels = []
        for j, (joint, low, high) in enumerate([("shoulder", -190, 60), ("elbow", -60, 190)]):
            drawn = np.degrees(np.concatenate([motion[:, j] for _, motion in motions]))
            low, high = min(low, drawn.min()), max(high, drawn.max())  # a lost filter can wind round
            y = alt.Y("angle:Q", title=f"{joint}, degrees", scale=alt.Scale(domain=[low, high]), axis=alt.Axis(tickCount=5))
            layers = []
            if shade is not None:
                layers.append(
                    alt.Chart(alt.Data(values=[{"a": shade.start - 0.5, "b": shade.stop - 0.5}]))
                    .mark_rect(color="#808080", opacity=0.15)
                    .encode(x=alt.X("a:Q", scale=alt.Scale(domain=[0, 59])), x2="b:Q")
                )
            if band is not None:
                middle, spread = np.degrees(band[0][:, j]), np.degrees(band[1][:, j])
                rows = [
                    {"frame": t, "angle": float(m - 2 * s), "top": float(m + 2 * s)}
                    for t, (m, s) in enumerate(zip(middle, spread))
                ]
                layers.append(
                    alt.Chart(alt.Data(values=rows)).mark_area(color=COLORS["filter"], opacity=0.2, clip=True).encode(x, y, y2="top:Q")
                )
            for name, motion in motions:
                rows = [{"frame": t, "angle": float(a), "who": name} for t, a in enumerate(np.degrees(motion[:, j]))]
                base = alt.Chart(alt.Data(values=rows)).encode(
                    x, y, color=legend(names), tooltip=["who:N", "frame:Q", alt.Tooltip("angle:Q", format=".1f")]
                )
                if name == "each frame alone":
                    layers.append(base.mark_circle(size=20, opacity=0.8, clip=True))
                elif name == "truth":
                    layers.append(base.mark_line(strokeWidth=7, opacity=0.5, clip=True))
                elif name == "smoother":
                    layers.append(base.mark_line(strokeWidth=2, strokeDash=[5, 4], clip=True))
                else:
                    layers.append(base.mark_line(strokeWidth=2, clip=True))
            if at is not None:
                layers.append(
                    alt.Chart(alt.Data(values=[{"frame": at}])).mark_rule(color="gray", strokeDash=[3, 3]).encode(x)
                )
            panels.append(alt.layer(*layers).properties(width=fit_width(420), height=140))
        return alt.vconcat(*panels, spacing=8).properties(usermeta=no_menu)

    def miss_map(pose, dots, hide_elbow):
        """The miss of every pose, with the guess as a ring."""
        shoulders, elbows = np.arange(-180, 90, 5), np.arange(-150, 150, 5)
        grid = np.radians(np.stack(np.meshgrid(shoulders + 2.5, elbows + 2.5), axis=-1))
        rows = [
            {"s": int(s), "s2": int(s) + 5, "e": int(e), "e2": int(e) + 5, "miss": round(float(m), 1)}
            for e, line in zip(elbows, miss_of(grid, dots, hide_elbow))
            for s, m in zip(shoulders, line)
        ]
        cells = (
            alt.Chart(alt.Data(values=rows), width=fit_width(380), height=fit_width(330))
            .mark_rect()
            .encode(
                x=alt.X("s:Q", title="shoulder, degrees", scale=alt.Scale(domain=[-180, 90], nice=False), axis=alt.Axis(values=[-180, -90, 0, 90])),
                x2="s2:Q",
                y=alt.Y("e:Q", title="elbow, degrees", scale=alt.Scale(domain=[-150, 150], nice=False), axis=alt.Axis(values=[-150, -75, 0, 75, 150])),
                y2="e2:Q",
                color=alt.Color(
                    "miss:Q",
                    scale=alt.Scale(type="sqrt", domain=[0, 60], range=["#0e3d7e", "#cce3fd"], clamp=True),
                    legend=alt.Legend(title="miss, cm", orient="top" if small.value else "right"),
                ),
                tooltip=["s:Q", "e:Q", "miss:Q"],
            )
        )
        s, e = np.degrees(pose)
        ring = alt.Chart(alt.Data(values=[{"s": float(s), "e": float(e)}])).encode(x="s:Q", y="e:Q")
        zero = alt.Chart(alt.Data(values=[{"e": 0}])).mark_rule(color="#191919", strokeDash=[4, 3]).encode(y="e:Q")
        return (
            cells + zero + ring.mark_point(size=200, strokeWidth=5, color="white", opacity=1)
            + ring.mark_point(size=200, strokeWidth=2.5, color="#f47230", opacity=1)
        ).properties(usermeta=no_menu)

    return angle_chart, arm_chart, fit_width, miss_map, no_menu


if __name__ == "__main__":
    app.run()
