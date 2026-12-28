import numpy as np

from detector.aim.angles import Wrap
from detector.backend import Training
from detector.config import InterpRange, PingRange, TickInterval


def Uniform(Low, High, Shape):
    return Training().random.uniform(Low, High, Shape)


def Normal(Shape):
    return Training().random.normal(size=Shape)


def Delay(Count):
    xp = Training()
    Ping = xp.clip(xp.exp(float(np.log(55)) + 0.6 * Normal(Count)), *PingRange)
    Milliseconds = Ping + Uniform(*InterpRange, Count) + Normal(Count) * Uniform(0, 12, Count)
    return xp.maximum(xp.round(Milliseconds / 1000 / TickInterval), 0).astype(int)


def Movement(Count, Length, Spread=900):
    xp = Training()
    Segments = Length // 30 + 2
    Speed = Uniform(230, 400, (Count, Segments)) * (Uniform(0, 1, (Count, Segments)) > 0.1)
    Heading = Uniform(0, 2 * np.pi, (Count, Segments))
    Wanted = xp.stack((Speed * xp.cos(Heading), Speed * xp.sin(Heading)), axis=-1)
    Index = (xp.arange(Length)[None] + (Uniform(0, 30, (Count, 1))).astype(int)) // 30
    Target = xp.take_along_axis(Wanted, xp.broadcast_to(Index[..., None], (Count, Length, 2)), axis=1)
    Kernel = 0.88 ** xp.arange(24) * 0.12
    Velocity = sum(Kernel[Lag] * xp.concatenate((xp.repeat(Target[:, :1], Lag, axis=1), Target[:, :Length - Lag]), axis=1)
                   for Lag in range(24)) / Kernel.sum()
    Position = xp.zeros((Count, Length, 3))
    Position[..., :2] = Uniform(-Spread, Spread, (Count, 1, 2)) + xp.cumsum(Velocity * TickInterval, axis=1)
    Jumping = Uniform(0, 1, (Count, 1)) < 0.2
    Time = (xp.arange(Length)[None] - Uniform(-60, Length, (Count, 1))) * TickInterval
    Height = Uniform(270, 600, (Count, 1)) * Time - 400 * Time**2
    Position[..., 2] = xp.where(Jumping & (Time > 0), xp.maximum(Height, 0), 0)
    return Position


def Follow(Goal):
    xp = Training()
    Count, Length = Goal.shape[:2]
    Speed = Uniform(0.04, 0.3, (Count, 1))
    Noise = Normal((Count, Length, 2)) * Uniform(0.05, 0.8, (Count, 1, 1))
    View = xp.zeros_like(Goal)
    View[:, 0] = Goal[:, 0] + Normal((Count, 2))
    for Tick in range(1, Length):
        View[:, Tick] = View[:, Tick - 1] + Wrap(Goal[:, Tick] - View[:, Tick - 1]) * Speed + Noise[:, Tick]
    return View


def Flick(View, Tick, Goal, Duration=None):
    xp = Training()
    Count, Length = View.shape[:2]
    Rows = xp.arange(Count)
    if Duration is None:
        Duration = Uniform(2, 20, Count).astype(int)
    Start = View[Rows, Tick - Duration]
    Steps = xp.arange(Length)[None] - (Tick - Duration)[:, None]
    Part = xp.clip(Steps / Duration[:, None], 0, 1)
    Overshoot = (Uniform(0, 0.12, Count) * (Uniform(0, 1, Count) < 0.3))[:, None]
    Ease = Part * Part * (3 - 2 * Part) + Overshoot * xp.sin(np.pi * Part)
    Moving = Start[:, None] + Wrap(Goal - Start)[:, None] * Ease[..., None]
    Result = xp.where(((Steps > 0) & (Steps <= Duration[:, None]))[..., None], Moving, View)
    After = Uniform(3, 25, (Count, 1))
    Since = xp.arange(Length)[None] - Tick
    Blend = xp.clip(Since / After, 0, 1)[..., None]
    Settled = Goal[:, None] + Wrap(Result - Goal[:, None]) * Blend + 0.15 * Normal(Result.shape)
    return xp.where((Since > 0)[..., None], Settled, Result)


def Degrade(Values):
    xp = Training()
    Count, Length = Values.shape[:2]
    Loss = xp.minimum(-0.008 * xp.log(1 - Uniform(0, 1, (Count, 1))), 0.05)
    Lost = Uniform(0, 1, (Count, Length)) < Loss
    Source = xp.broadcast_to(xp.arange(Length), (Count, Length))
    Held = xp.where(Lost, xp.maximum(Source - 1, 0), Source)
    for _ in range(2):
        Held = xp.take_along_axis(Held, Held, axis=1)
    return Values[xp.arange(Count)[:, None], Held]
