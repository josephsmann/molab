# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "altair>=6.0",
#     "anywidget>=0.9",
#     "marimo>=0.26.0",
#     "numpy>=2.0",
#     "traitlets>=5.14",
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

    You make the recording yourself, so here, unlike in real life, you can check the answer.
    Each part adds one idea and asks you to predict before you look.
    """)


@app.cell(hide_code=True)
def _(small):
    small


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## First, make a recording

    Draw how the two angles change over the two seconds. It starts with a swing, and you can make it any motion you like.

    - **Pose the arm:** pick a frame with the slider, then drag the hand or the elbow.
    - **Shape the curves:** click a curve's panel to add a pose, and drag its points up, down or sideways.

    The arm glides from each pose to the next, and the shoulder stays in place. When you let go, a pretend camera
    records the motion, with noise in every dot: filled for the hand, hollow for the elbow.
    """)


@app.cell(hide_code=True)
def _(draw):
    draw


@app.cell(hide_code=True)
def _(mo, noise, save_recording, take):
    mo.vstack(
        [
            mo.hstack([noise, take], justify="start", gap=2, wrap=True),
            mo.md("<small>Each recording number is the same motion filmed again, with new noise.</small>"),
            save_recording,
        ]
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The motion, recreated from the dots

    The blue motion is worked out from the noisy dots alone. The model never sees what you drew, which is the gray one.
    Change the drawing or the noise, and it starts over.
    """)


@app.cell(hide_code=True, expand_output=True)
def _(angle_chart, arm_chart, dots, error, frame, mo, place, truth, whole):
    mo.vstack(
        [
            frame,
            mo.hstack(
                [
                    arm_chart(
                        [("drawn", place(truth[frame.value])), ("recreated", place(whole[frame.value]))],
                        dots=dots[frame.value],
                        all_dots=dots,
                        paths=[("drawn", place(truth)), ("recreated", place(whole))],
                    ),
                    angle_chart([("drawn", truth), ("recreated", whole)], at=frame.value),
                ],
                justify="start",
                wrap=True,
            ),
            mo.md(
                f"The recreated angles are typically **{error(whole):.1f}°** off. Part 2 shows how the model finds them, "
                "and calls this motion the whole fit."
            ),
            mo.md(
                "Parts 2 to 4 work on this recording too. Their answers describe the swing it starts with, "
                "so a motion of your own may behave differently."
            ),
        ]
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. One frame: guess the pose, compare the picture

    Two angles are all there is to know about the arm. Going **forward**, from angles to dots, is easy.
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

    All 60 frames are solved together, 120 angles at once.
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
    Below is the plumbing: the motion and its noise, the sliders, the charts and the drawing widget. None of it is needed to follow the ideas.
    """)


@app.cell
def _():
    import altair as alt
    import anywidget
    import marimo as mo
    import numpy as np
    import traitlets

    return alt, anywidget, mo, np, traitlets


@app.cell
def _(draw, motion_from, np):
    DT, FRAMES = 1 / 30, 60
    CHEST = np.array([8.0, -15.0])  # where a tracker puts a hand that it can't see

    truth = np.radians(motion_from(draw.value["poses"], FRAMES))  # the motion drawn at the top
    return CHEST, DT, FRAMES, truth


@app.cell
def _(np):
    def motion_from(poses, frames):
        """A smooth curve through the poses [frame, shoulder, elbow], in degrees. It never swings past a pose."""
        poses = np.array(poses, dtype=float)
        at, angle = poses[:, 0], poses[:, 1:]
        gap = np.diff(at)[:, None]
        climb = np.diff(angle, axis=0) / gap

        # how fast each joint turns as it passes each pose: not at all where it turns back
        before, after = climb[:-1], climb[1:]
        same_way = before * after > 0
        between = np.where(same_way, 2 * before * after / np.where(same_way, before + after, 1), 0)
        speed = np.concatenate([climb[:1], between, climb[-1:]])

        t = np.arange(frames)
        k = np.clip(np.searchsorted(at, t, side="right") - 1, 0, len(at) - 2)  # the pose before each frame
        u = ((t - at[k]) / gap[k, 0])[:, None]
        return (
            angle[k] * (1 + 2 * u) * (1 - u) ** 2
            + gap[k] * speed[k] * u * (1 - u) ** 2
            + angle[k + 1] * u**2 * (3 - 2 * u)
            + gap[k] * speed[k + 1] * u**2 * (u - 1)
        )

    return (motion_from,)


@app.cell
def _(FRAMES, np, place, truth):
    def record(noise, take):
        """The dots a camera would report: the true positions plus noise."""
        return place(truth) + np.random.default_rng(take).normal(0, noise, (FRAMES, 4))

    def error(motion, frames=slice(None)):
        """Typical error of the joint angles against the truth, in degrees."""
        return np.degrees(np.sqrt(np.mean((motion - truth)[frames] ** 2)))

    return error, record


@app.cell
def _(accel, dots, fit_recording, noise):
    whole = fit_recording(dots, noise.value, accel.value)
    alone = fit_recording(dots, noise.value, 1e6)  # any motion allowed, so only the dots count
    return alone, whole


@app.cell
def _(noise, record, take):
    dots = record(noise.value, take.value)
    return (dots,)


@app.cell(hide_code=True)
def _(dots, draw):
    # show the dots in the drawing, with the poses they were filmed from
    draw.widget.recording = {"poses": draw.value["poses"], "dots": dots.round(1).tolist()}


@app.cell(hide_code=True)
def _(DT, dots, mo, np, truth):
    _table = np.column_stack([np.arange(len(dots)), np.arange(len(dots)) * DT, dots, np.degrees(truth)])
    _names = "frame,seconds,elbow_x_cm,elbow_y_cm,hand_x_cm,hand_y_cm,true_shoulder_deg,true_elbow_deg"
    _rows = [f"{int(row[0])}," + ",".join(f"{x:.3f}" for x in row[1:]) for row in _table]
    save_recording = mo.download(
        "\n".join([_names, *_rows]).encode(), filename="arm_recording.csv", mimetype="text/csv", label="Download the data"
    )
    return (save_recording,)


@app.cell
def _(np, place):
    # part 1 keeps to a frame of its own, whatever motion is drawn
    one_frame = place(np.radians([-50, 75])) + np.random.default_rng(5).normal(0, 3, (60, 4))[33]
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
        "drawn": "#a0a0a0",
        "your guess": "#257de0",
        "whole fit": "#257de0",
        "recreated": "#257de0",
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
                .mark_line(strokeWidth=4 if name in ("truth", "drawn") else 1.5, opacity=0.5 if name in ("truth", "drawn") else 1)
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
                    strokeWidth=10 if name in ("truth", "drawn") else 4, strokeCap="round", strokeJoin="round",
                    opacity=0.6 if name in ("truth", "drawn") else 1,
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
                elif name in ("truth", "drawn"):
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


@app.cell(hide_code=True)
def _(DrawMotion, mo):
    draw = mo.ui.anywidget(DrawMotion())
    return (draw,)


@app.cell(hide_code=True)
def _(anywidget, traitlets):
    # each pose: the frame, then the shoulder and the elbow in degrees
    SWING = [[0, -100, 30], [7, -105, 35], [22, -147, 100], [31, -75, 90], [40, -9, 30], [59, -5, 80]]

    class DrawMotion(anywidget.AnyWidget):
        """Draws a motion as a few poses, and shows the dots that the camera saw."""

        poses = traitlets.List(SWING).tag(sync=True)
        swing = traitlets.List(SWING).tag(sync=True)
        recording = traitlets.Dict({}).tag(sync=True)
        _esm = r"""
        const UPPER = 30, FORE = 25, LAST = 59, GAP = 2;
        const RANGE = [[-180, 90], [0, 150]]; // degrees: shoulder, elbow
        const rad = Math.PI / 180;
        const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

        // the smooth curve through the poses; motion_from does the same in Python
        function at(poses, frame) {
          const n = poses.length;
          let k = 0;
          while (k < n - 2 && frame >= poses[k + 1][0]) k++;
          const climb = (i, j) => (poses[i + 1][j] - poses[i][j]) / (poses[i + 1][0] - poses[i][0]);
          const slope = (i, j) => {
            if (i === 0) return climb(0, j);
            if (i === n - 1) return climb(n - 2, j);
            const a = climb(i - 1, j), b = climb(i, j);
            return a * b > 0 ? (2 * a * b) / (a + b) : 0;
          };
          const h = poses[k + 1][0] - poses[k][0], u = (frame - poses[k][0]) / h;
          return [1, 2].map((j) =>
            poses[k][j] * (1 + 2 * u) * (1 - u) ** 2 + h * slope(k, j) * u * (1 - u) ** 2 +
            poses[k + 1][j] * u * u * (3 - 2 * u) + h * slope(k + 1, j) * u * u * (u - 1));
        }

        function place([shoulder, elbow]) {
          const s = shoulder * rad, both = (shoulder + elbow) * rad;
          const ex = UPPER * Math.cos(s), ey = UPPER * Math.sin(s);
          return [ex, ey, ex + FORE * Math.cos(both), ey + FORE * Math.sin(both)];
        }

        // an angle can be written many ways, 360 degrees apart: take the one the shoulder can reach
        const reachable = (s) => clamp(((((s + 45 + 180) % 360) + 360) % 360) - 180 - 45, ...RANGE[0]);

        function poseForHand(x, y) {
          const r = clamp(Math.hypot(x, y), 1, UPPER + FORE);
          const c = (r * r - UPPER ** 2 - FORE ** 2) / (2 * UPPER * FORE);
          const e = clamp(Math.acos(clamp(c, -1, 1)) / rad, ...RANGE[1]);
          const lean = Math.atan2(FORE * Math.sin(e * rad), UPPER + FORE * Math.cos(e * rad));
          return [reachable((Math.atan2(y, x) - lean) / rad), e];
        }

        function el(tag, attrs, parent, text) {
          const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
          for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
          if (text !== undefined) node.textContent = text;
          if (parent) parent.appendChild(node);
          return node;
        }

        function render({ model, el: root }) {
          let poses = structuredClone(model.get("poses"));
          let now = poses.length > 3 ? poses[2][0] : 0; // the frame on show
          let playing = 0;

          root.classList.add("draw-motion");
          const box = root.appendChild(document.createElement("div"));
          box.className = "panels";
          const SIZE = 300, scale = SIZE / 124;
          const arm = el("svg", { viewBox: `0 0 ${SIZE} ${SIZE + 18}`, class: "arm", role: "group", "aria-label": "The arm" }, box);
          const W = 440, H = 300, LEFT = 46, RIGHT = 10, TALL = 104, TOPS = [22, 168];
          const curves = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "curves", role: "group", "aria-label": "The two angles over time" }, box);
          const px = (x) => SIZE / 2 + x * scale, py = (y) => SIZE / 2 - y * scale;
          const fx = (f) => LEFT + (f / LAST) * (W - LEFT - RIGHT);
          const ay = (j, a) => TOPS[j] + TALL * (1 - (a - RANGE[j][0]) / (RANGE[j][1] - RANGE[j][0]));

          // the parts that stay the same
          el("circle", { cx: px(0), cy: py(0), r: (UPPER + FORE) * scale, class: "reach" }, arm);
          const dotLayer = el("g", {}, arm);
          const path = el("path", { class: "path" }, arm);
          const limb = el("path", { class: "limb" }, arm);
          el("circle", { cx: px(0), cy: py(0), r: 5, class: "pin" }, arm);
          const seen = [0, 1].map(() => el("circle", { r: 7, class: "seen" }, arm));
          const grips = ["elbow", "hand"].map((name) => {
            const g = el("circle", { r: 9, class: "grip", tabindex: 0, role: "button", "aria-label": `Drag the ${name}` }, arm);
            el("title", {}, g, `Drag the ${name}`);
            return g;
          });
          const caption = el("text", { x: SIZE / 2, y: SIZE + 12, class: "label", "text-anchor": "middle" }, arm);

          const TITLES = ["shoulder, degrees (−90 hangs down)", "elbow, degrees (0 is straight)"];
          const TICKS = [[-180, -90, 0, 90], [0, 50, 100, 150]];
          const lines = [0, 1].map((j) => {
            el("text", { x: LEFT, y: TOPS[j] - 8, class: "label" }, curves, TITLES[j]);
            for (const a of TICKS[j]) {
              el("line", { x1: LEFT, x2: W - RIGHT, y1: ay(j, a), y2: ay(j, a), class: "grid" }, curves);
              el("text", { x: LEFT - 11, y: ay(j, a) + 4, class: "tick", "text-anchor": "end" }, curves, String(a).replace("-", "−"));
            }
            return el("path", { class: "line" }, curves);
          });
          for (const f of [0, 10, 20, 30, 40, 50]) el("text", { x: fx(f), y: H - 12, class: "tick", "text-anchor": "middle" }, curves, f);
          el("text", { x: W - RIGHT, y: H - 12, class: "tick", "text-anchor": "end" }, curves, "frame");
          const cursor = el("line", { y1: TOPS[0], y2: TOPS[1] + TALL, class: "cursor" }, curves);
          const pads = [0, 1].map((j) =>
            el("rect", { x: LEFT, y: TOPS[j], width: W - LEFT - RIGHT, height: TALL, class: "pad", role: "button",
              "aria-label": `Add a pose on the ${["shoulder", "elbow"][j]} curve` }, curves));
          const pointLayer = el("g", {}, curves);

          const bar = root.appendChild(document.createElement("div"));
          bar.className = "bar";
          const button = (text, action) => {
            const b = bar.appendChild(document.createElement("button"));
            b.textContent = text;
            b.type = "button";
            b.onclick = action;
            return b;
          };
          const play = button("Play", () => (playing ? stop() : start()));
          const scrub = bar.appendChild(document.createElement("input"));
          Object.assign(scrub, { type: "range", min: 0, max: LAST, step: 1 });
          scrub.setAttribute("aria-label", "frame on show");
          scrub.oninput = () => { stop(); now = +scrub.value; draw(); };
          const remove = button("Remove this pose", () => {
            const i = chosen();
            if (i > 0 && i < poses.length - 1) { poses.splice(i, 1); send(); }
          });
          button("Start empty", () => { stop(); poses = [[0, -90, 20], [LAST, -90, 20]]; now = 0; send(); });
          button("Back to the swing", () => { stop(); poses = structuredClone(model.get("swing")); now = poses[2][0]; send(); });

          const chosen = () => poses.findIndex((p) => p[0] === Math.round(now));
          const tidy = (p) => [p[0], ...[1, 2].map((j) => Math.round(clamp(p[j], ...RANGE[j - 1])))];

          // the pose at a frame: the one there, a close neighbor, or a new one on the curve
          function poseAt(frame) {
            frame = Math.round(clamp(frame, 0, LAST));
            let i = poses.findIndex((p) => Math.abs(p[0] - frame) < GAP);
            if (i < 0) {
              i = poses.findIndex((p) => p[0] > frame);
              poses.splice(i, 0, tidy([frame, ...at(poses, frame)]));
            }
            now = poses[i][0];
            return poses[i]; // the pose itself, so a drag keeps hold of it
          }

          function send() {
            poses = poses.map(tidy);
            model.set("poses", structuredClone(poses));
            model.save_changes();
            draw();
          }

          function draw() {
            const pose = at(poses, now), p = place(pose), f = Math.round(now);
            limb.setAttribute("d", `M${px(0)},${py(0)}L${px(p[0])},${py(p[1])}L${px(p[2])},${py(p[3])}`);
            grips.forEach((g, i) => { g.setAttribute("cx", px(p[2 * i])); g.setAttribute("cy", py(p[2 * i + 1])); });
            const steps = Array.from({ length: 2 * LAST + 1 }, (_, i) => i / 2);
            const way = steps.map((t) => place(at(poses, t)));
            path.setAttribute("d", "M" + way.map((q) => `${px(q[2]).toFixed(1)},${py(q[3]).toFixed(1)}`).join("L"));
            lines.forEach((line, j) =>
              line.setAttribute("d", "M" + steps.map((t) => `${fx(t).toFixed(1)},${ay(j, at(poses, t)[j]).toFixed(1)}`).join("L")));
            cursor.setAttribute("x1", fx(now));
            cursor.setAttribute("x2", fx(now));
            caption.textContent = `frame ${f}: shoulder ${Math.round(pose[0])}°, elbow ${Math.round(pose[1])}°`.replace("-", "−");
            scrub.value = f;
            const i = chosen();
            remove.disabled = !(i > 0 && i < poses.length - 1);

            // the noisy dots, hidden while they belong to an older motion
            const { poses: of, dots } = model.get("recording");
            const fresh = dots && JSON.stringify(of) === JSON.stringify(poses);
            dotLayer.style.display = fresh ? "" : "none";
            seen.forEach((ring, k) => {
              ring.style.display = fresh ? "" : "none";
              if (!fresh) return;
              ring.setAttribute("cx", px(dots[f][2 * k]));
              ring.setAttribute("cy", py(dots[f][2 * k + 1]));
            });
            drawPoints(i);
          }

          function drawPoints(i) {
            // reuse the points, so that a drag and the keyboard keep hold of theirs
            while (pointLayer.childNodes.length > 2 * poses.length) pointLayer.lastChild.remove();
            while (pointLayer.childNodes.length < 2 * poses.length) {
              const c = el("circle", { r: 7, tabindex: 0, role: "slider" }, pointLayer);
              const mine = () => { const k = [...pointLayer.childNodes].indexOf(c); return [k >> 1, k % 2]; };
              c.onpointerdown = (e) => { const [k, j] = mine(); stop(); now = poses[k][0]; drag(c, e, curves, movePoint(poses[k], j)); };
              c.onfocus = () => { stop(); now = poses[mine()[0]][0]; draw(); };
              c.onkeydown = (e) => key(e, ...mine());
            }
            poses.forEach((p, k) => [0, 1].forEach((j) => {
              const c = pointLayer.childNodes[2 * k + j];
              c.setAttribute("cx", fx(p[0]));
              c.setAttribute("cy", ay(j, p[j + 1]));
              c.setAttribute("class", k === i ? "point on" : "point");
              c.setAttribute("aria-label", `${["shoulder", "elbow"][j]} at frame ${p[0]}`);
              c.setAttribute("aria-valuemin", RANGE[j][0]);
              c.setAttribute("aria-valuemax", RANGE[j][1]);
              c.setAttribute("aria-valuenow", Math.round(p[j + 1]));
            }));
          }

          function shift(pose, frame) { // the first and last pose stay at the ends, and poses never cross
            const k = poses.indexOf(pose);
            if (k > 0 && k < poses.length - 1)
              pose[0] = Math.round(clamp(frame, poses[k - 1][0] + GAP, poses[k + 1][0] - GAP));
            now = pose[0];
          }

          const movePoint = (pose, j) => (x, y) => {
            shift(pose, ((x - LEFT) / (W - LEFT - RIGHT)) * LAST);
            const [lo, hi] = RANGE[j];
            pose[j + 1] = clamp(lo + (hi - lo) * (1 - (y - TOPS[j]) / TALL), lo, hi);
          };

          function key(e, k, j) {
            const pose = poses[k], turn = { ArrowUp: 2, ArrowDown: -2 }[e.key], step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
            if (turn) pose[j + 1] = clamp(pose[j + 1] + turn, ...RANGE[j]);
            else if (step) shift(pose, pose[0] + step);
            else if (e.key === "Delete" || e.key === "Backspace") return void remove.click();
            else return;
            e.preventDefault();
            send();
          }

          function drag(node, e, svg, move) {
            e.preventDefault();
            e.stopPropagation();
            node.setPointerCapture(e.pointerId);
            let moved = false;
            const go = (ev) => {
              const r = svg.getBoundingClientRect(), view = svg.viewBox.baseVal;
              move(((ev.clientX - r.left) / r.width) * view.width, ((ev.clientY - r.top) / r.height) * view.height);
              moved = true;
              draw();
            };
            const end = () => {
              node.removeEventListener("pointermove", go);
              node.removeEventListener("pointerup", end);
              node.removeEventListener("pointercancel", end);
              if (moved) send();
            };
            node.addEventListener("pointermove", go);
            node.addEventListener("pointerup", end);
            node.addEventListener("pointercancel", end);
            draw();
          }

          grips.forEach((grip, k) => {
            grip.onpointerdown = (e) => {
              stop();
              let pose; // made on the first move, so that a mere click changes nothing
              drag(grip, e, arm, (sx, sy) => {
                pose ??= poseAt(now);
                const x = (sx - SIZE / 2) / scale, y = (SIZE / 2 - sy) / scale;
                if (k === 0) pose[1] = reachable(Math.atan2(y, x) / rad);
                else [pose[1], pose[2]] = poseForHand(x, y);
              });
            };
            grip.onkeydown = (e) => {
              const turn = { ArrowUp: 2, ArrowRight: 2, ArrowDown: -2, ArrowLeft: -2 }[e.key];
              if (!turn) return;
              e.preventDefault();
              stop();
              poseAt(now)[k + 1] += turn;
              send();
            };
          });

          pads.forEach((pad, j) => {
            pad.onclick = (e) => {
              stop();
              const r = curves.getBoundingClientRect();
              const x = ((e.clientX - r.left) / r.width) * W, y = ((e.clientY - r.top) / r.height) * H;
              const pose = poseAt(((x - LEFT) / (W - LEFT - RIGHT)) * LAST);
              movePoint(pose, j)(fx(pose[0]), y);
              send();
            };
          });

          function start() {
            play.textContent = "Pause";
            const begun = performance.now() - (now >= LAST ? 0 : (now / 30) * 1000);
            const tick = (time) => {
              now = Math.min(LAST, Math.max(0, ((time - begun) / 1000) * 30));
              draw();
              if (now >= LAST) return stop();
              playing = requestAnimationFrame(tick);
            };
            playing = requestAnimationFrame(tick);
          }
          function stop() {
            cancelAnimationFrame(playing);
            playing = 0;
            now = Math.round(now);
            play.textContent = "Play";
          }

          function drawDots() {
            dotLayer.replaceChildren();
            for (const d of model.get("recording").dots ?? [])
              for (const k of [0, 1]) el("circle", { cx: px(d[2 * k]), cy: py(d[2 * k + 1]), r: 2, class: k ? "dot" : "dot elbow" }, dotLayer);
            draw();
          }
          model.on("change:recording", drawDots);
          drawDots();
          return () => { stop(); model.off("change:recording", drawDots); };
        }

        export default { render };
        """
        _css = r"""
        .draw-motion { font-family: inherit; color: inherit; max-width: 860px; padding: 4px; }
        .draw-motion .panels { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }
        .draw-motion svg { overflow: visible; }
        .draw-motion .arm { flex: 1 1 240px; max-width: 340px; min-width: 0; }
        .draw-motion .curves { flex: 1.5 1 280px; max-width: 500px; min-width: 0; }
        .draw-motion .reach { fill: currentColor; fill-opacity: 0.03; stroke: currentColor; stroke-opacity: 0.2; }
        .draw-motion .path { fill: none; stroke: currentColor; stroke-opacity: 0.3; stroke-width: 1.5; }
        .draw-motion .limb { fill: none; stroke: #a0a0a0; stroke-width: 10; stroke-linecap: round; stroke-linejoin: round; }
        .draw-motion .line { fill: none; stroke: #a0a0a0; stroke-width: 4; stroke-linejoin: round; }
        .draw-motion .pin { fill: currentColor; }
        .draw-motion .dot { fill: #808080; fill-opacity: 0.6; }
        .draw-motion .dot.elbow { fill: none; stroke: #808080; stroke-opacity: 0.8; }
        .draw-motion .seen { fill: none; stroke: currentColor; stroke-width: 2; pointer-events: none; }
        .draw-motion .grip, .draw-motion .point { fill: #257de0; stroke: #fff; stroke-width: 2; cursor: grab; touch-action: none; outline: none; }
        .draw-motion .point { fill: #fff; stroke: #257de0; }
        .draw-motion .point.on { fill: #257de0; stroke: #fff; }
        .draw-motion .grip:focus-visible, .draw-motion .point:focus-visible { stroke: currentColor; stroke-width: 3; }
        .draw-motion .grid { stroke: currentColor; stroke-opacity: 0.12; }
        .draw-motion .cursor { stroke: currentColor; stroke-opacity: 0.5; stroke-dasharray: 3 3; }
        .draw-motion .pad { fill: transparent; cursor: copy; }
        .draw-motion text { fill: currentColor; font-size: 12px; }
        .draw-motion .tick { opacity: 0.7; font-size: 11px; }
        .draw-motion .bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 8px; }
        .draw-motion .bar input { flex: 1 1 140px; max-width: 240px; accent-color: #257de0; }
        .draw-motion button { font: inherit; font-size: 14px; color: inherit; background: transparent; border: 1px solid color-mix(in srgb, currentColor 30%, transparent); border-radius: 6px; padding: 5px 10px; cursor: pointer; }
        .draw-motion button:hover:enabled { background: color-mix(in srgb, currentColor 8%, transparent); }
        .draw-motion button:disabled { opacity: 0.4; cursor: default; }
        """

    return (DrawMotion,)


if __name__ == "__main__":
    app.run()
