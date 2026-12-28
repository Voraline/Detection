import numpy as np

from detector.aim.angles import Quantise, Wrap
from detector.backend import Module
from detector.config import BacktrackShare, LagTicks, YawStep


def Pack(Shots):
    def Padded(Array):
        return np.concatenate((Array, np.repeat(Array[-1:], LagTicks - len(Array), axis=0)))

    return dict(Window=np.array([Shot["Window"] for Shot in Shots]),
                Angles=np.array([Padded(Shot["Angles"]) for Shot in Shots]),
                Radii=np.array([Padded(Shot["Radii"]) for Shot in Shots]),
                Weapon=np.array([Shot["Weapon"] for Shot in Shots]))


def SimulateSilentAim(Batch, Fov):
    Original = Batch["Commands"]
    xp = Module(Original)
    Count, Centre = len(Original), Original.shape[1] // 2
    Radius = Fov * xp.sqrt(xp.random.uniform(size=Count))
    Direction = xp.random.uniform(0, 2 * np.pi, Count)
    Scale = xp.maximum(xp.cos(xp.radians(Original[:, Centre, 0])), 0.1)
    Shift = xp.stack((Radius * xp.sin(Direction), Radius * xp.cos(Direction) / Scale), axis=-1)
    Window = Original + Shift[:, None]
    Window[..., 0] = xp.clip(Window[..., 0], -89, 89)
    Visible = xp.random.uniform(size=Count) < 0.5
    Held = xp.random.uniform(size=Count) < 0.15
    Lag = xp.random.uniform(0, LagTicks, Count).astype(int)
    Record = Batch["Angles"][xp.arange(Count), Lag, 1] + 0.5 * xp.random.normal(size=(Count, 2))
    Behind = xp.random.uniform(size=Count) < BacktrackShare
    Flicked = Quantise(xp.where(Behind[:, None], Record, Original[:, Centre]))
    Window[:, Centre] = xp.where(Visible[:, None], Flicked, Window[:, Centre])
    Window[:, Centre + 1] = xp.where((Visible & Held)[:, None], Flicked, Window[:, Centre + 1])
    return {**Batch, "Window": Window[xp.arange(Count)[:, None], Batch["Source"]]}


def Separation(First, Second):
    xp = Module(First)
    Delta = Wrap(Second - First)
    Scale = xp.cos(xp.radians((First[..., 0] + Second[..., 0]) / 2))
    return xp.hypot(Delta[..., 0], Delta[..., 1] * Scale)


def HitscanFeatures(Batch):
    Window, Radii = Batch["Window"], Batch["Radii"]
    xp = Module(Window)
    Centre = Window.shape[1] // 2
    Steps = Separation(Window[:, Centre - 4:Centre + 4], Window[:, Centre - 3:Centre + 5])
    Gaps = xp.stack([Separation(Window[:, Centre - 1], Window[:, Centre + Ahead]) for Ahead in (1, 2, 3)], axis=1)
    Flick = Separation(Window[:, Centre - 1], Window[:, Centre])
    Usual = xp.median(Separation(Window[:, :-1], Window[:, 1:]), axis=1)
    Before, After = Window[:, Centre - 2:Centre], Window[:, Centre + 1:Centre + 4]
    Return = xp.stack([Separation(Before[:, First], After[:, Second])
                       for First in range(2) for Second in range(3)], axis=1).min(1)
    Middle = Window[:, Centre - 1] + Wrap(Window[:, Centre + 1] - Window[:, Centre - 1]) / 2
    Bend = Separation(Middle, Window[:, Centre])
    Held = (Steps < YawStep / 2).sum(1)
    OnTarget = []
    for At in (Centre - 3, Centre - 2, Centre - 1, Centre, Centre + 1, Centre + 2):
        Delta = Wrap(Batch["Angles"] - Window[:, At][:, None, None])
        Scale = xp.cos(xp.radians(Window[:, At, 0]))[:, None, None]
        Miss = xp.hypot(Delta[..., 0], Delta[..., 1] * Scale)
        OnTarget += [Miss.min((1, 2)), (Miss / Radii).min((1, 2))]
    return xp.column_stack([Steps, Gaps, Flick, Flick - Gaps.min(1), Flick / (Usual + YawStep), *OnTarget,
                            Radii.mean((1, 2)), Batch["Weapon"],
                            Return, Return / (Flick + YawStep), Bend, Bend / (Flick + YawStep), Held])
