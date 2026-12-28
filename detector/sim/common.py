import numpy as np

from detector.aim.angles import Wrap
from detector.backend import Training
from detector.config import (
    ArrivalTicks, BurstChance, BurstLength, InterpRange, MedianPing, PingRange, PingSpread, SpikeChance, SpikeRange,
    TickInterval
)


def Uniform(Low, High, Shape):
    return Training().random.uniform(Low, High, Shape)


def Normal(Shape):
    return Training().random.normal(size=Shape)


def Ping(Count):
    xp = Training()
    Base = xp.clip(xp.exp(float(np.log(MedianPing)) + PingSpread * Normal(Count)), *PingRange)
    Spiking = Uniform(0, 1, Count) < SpikeChance
    return Base + xp.where(Spiking, Uniform(*SpikeRange, Count), 0.0)


def Delay(Count, Latency=None):
    """Ticks between what the attacker saw and the server's present: latency, interp and jitter."""
    xp = Training()
    Latency = Ping(Count) if Latency is None else Latency
    Milliseconds = Latency + Uniform(*InterpRange, Count) + Normal(Count) * (2 + 0.08 * Latency)
    return xp.maximum(xp.round(Milliseconds / 1000 / TickInterval), 0).astype(int)


def Arrivals(Count, Length, Latency=None):
    """Extra ticks each user command waits before the server runs it (jitter plus loss bursts)."""
    xp = Training()
    Latency = Ping(Count) if Latency is None else Latency
    Sigma = (Uniform(0.05, 0.45, Count) * (1 + Latency / 200))[:, None]
    Late = xp.round(xp.abs(Normal((Count, Length))) * Sigma).astype(int)
    Start = Uniform(0, Length, (Count, 1)).astype(int)
    Size = Uniform(*BurstLength, (Count, 1)).astype(int)
    Into = xp.arange(Length)[None] - Start
    Burst = (Uniform(0, 1, (Count, 1)) < BurstChance) & (Into >= 0) & (Into < Size)
    Late = xp.where(Burst, xp.maximum(Late, Size - Into), Late)
    return xp.minimum(Late, ArrivalTicks)


def Latest(Late, Ticks):
    """Newest command the server has run by each tick. Two in one tick hide the first one."""
    xp = Training()
    Count, Length = Late.shape
    Rows = xp.arange(Count)[:, None]
    Result = xp.clip(Ticks - ArrivalTicks, 0, Length - 1)
    for Age in range(ArrivalTicks, -1, -1):
        At = xp.clip(Ticks - Age, 0, Length - 1)
        Result = xp.where(Late[Rows, At] <= Age, At, Result)
    return Result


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
    Speed = Uniform(0.06, 0.35, (Count, 1))
    Tremor = Uniform(0.03, 0.4, (Count, 1))
    Shake = Normal((Count, Length, 2))
    Reaction = Uniform(0, 12, Count).astype(int)
    Seen = Goal[xp.arange(Count)[:, None], xp.maximum(xp.arange(Length)[None] - Reaction[:, None], 0)]
    View = xp.zeros_like(Goal)
    View[:, 0] = Goal[:, 0] + Normal((Count, 2))
    for Tick in range(1, Length):
        Move = Wrap(Seen[:, Tick] - View[:, Tick - 1]) * Speed
        Size = xp.abs(Move).sum(-1, keepdims=True)
        View[:, Tick] = View[:, Tick - 1] + Move + Shake[:, Tick] * (Tremor + 0.08 * Size)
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
    Source = Latest(Arrivals(Count, Length), xp.broadcast_to(xp.arange(Length), (Count, Length)))
    return Values[xp.arange(Count)[:, None], Source]
