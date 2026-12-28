import numpy as np

from detector.aim.angles import Angular, Look, Quantise
from detector.aim.ballistics import Basis, Extrapolate, Lift, Solve, Table
from detector.backend import Training
from detector.config import (
    BodyHeight, EyeHeight, Flight, KindRanges, Kinds, SplashHeight, SplashKinds, SplashRadius, SplashShare, TraceRange
)
from detector.sim.common import Degrade, Flick, Follow, Movement, Normal, Ping, Uniform

Targets, Shot = 11, 40


def ProjectileBatch(Count):
    xp = Training()
    Length = Shot - 3 + Flight
    Own = Movement(Count, Shot + 8)
    Others = Movement(Count * Targets, Length).reshape(Count, Targets, Length, 3)
    Rows = xp.arange(Count)
    Kind = Uniform(0, len(Kinds), Count).astype(int)
    Ranges = xp.array([KindRanges[Name] for Name in Kinds], float)[Kind]
    Range = Ranges[:, 0] + (Ranges[:, 1] - Ranges[:, 0]) * Uniform(0, 1, Count)
    Heading = Uniform(0, 2 * np.pi, Count)
    Beside = xp.column_stack((Range * xp.cos(Heading), Range * xp.sin(Heading), xp.zeros(Count)))
    Others[:, 0] += (Own[:, Shot] + Beside - Others[:, 0, Shot])[:, None]
    Low = xp.array([1100.0, 2000.0, 1800.0, 2400.0, 1100.0, 900.0, 1020.0, 3000.0, 1500.0])
    High = xp.array([1100.0, 2000.0, 2600.0, 2400.0, 1200.0, 2400.0, 1020.0, 3000.0, 3000.0])
    Speed = Low[Kind] + (High - Low)[Kind] * Uniform(0, 1, Count)
    Fast = (Kind == 0) & (Uniform(0, 1, Count) < 0.4)
    Speed = xp.where(Fast, xp.where(Uniform(0, 1, Count) < 0.5, 1540.0, 1980.0), Speed)
    View = Follow(Look(Others[:, 0, :Shot + 8] - Own))
    Ahead = Others[:, 0, Shot - 3:]
    Present = xp.ones(Ahead.shape[:2], bool)
    Eye = Own[:, Shot] + xp.array([0, 0, EyeHeight])
    Lead, Valid = Solve(Eye, Ahead, Present, Kind, xp.where(Uniform(0, 1, Count) < 0.5, SplashHeight, BodyHeight), Speed)
    Skilled = ((Uniform(0, 1, Count) < 0.5) & Valid)[:, None]
    Goal = xp.where(Skilled, Lead + Normal((Count, 2)) * Uniform(0.3, 5, (Count, 1)), View[:, Shot])
    View = Degrade(Quantise(Flick(View, Shot, Goal)))
    Fired = View[Rows, Shot - Uniform(0, 3, Count).astype(int)]
    View[:, Shot] = Fired
    Distance = xp.where(Uniform(0, 1, Count) < 0.6, TraceRange[1], Uniform(*TraceRange, Count))
    Forward, Right, Up = Basis(Fired)
    Pick = Uniform(0, 3, Count).astype(int)
    Side = Table(Own, 3)[Kind, Pick]
    Height = Table(Own, 4)[Kind, (Uniform(0, 1, Count) < 0.15).astype(int)]
    Direction = (Distance - Table(Own, 2)[Kind])[:, None] * Forward - Side[:, None] * Right - Height[:, None] * Up
    Jitter = xp.where(Lift(Kind, Speed) > 0, 0.4, 0.05)
    Launch = Look(Direction) + Jitter[:, None] * Normal((Count, 2))
    Ticks = xp.arange(-8, 5)
    Views = View[:, Shot + Ticks]
    Chosen = Angular(Views, Launch[:, None]).argmin(1)
    Held = Views[Rows, Chosen]
    Eye = Own[Rows, Shot + Ticks[Chosen]] + xp.array([0, 0, EyeHeight])
    Repeated = xp.repeat(Eye, Targets, axis=0)
    Tracks = Others[:, :, Shot - 3:].reshape(Count * Targets, Flight, 3)
    Alive = xp.ones((Count * Targets, Flight), bool)
    Speeds, Indices = xp.repeat(Speed, Targets), xp.repeat(Kind, Targets)
    Linear, Seeing = Extrapolate(Tracks, Alive)
    Mix = xp.repeat(Uniform(0, 0.8, (Count, 1)), Targets, axis=0)[..., None]
    Guessed = Linear + Mix * (Tracks - Linear)
    Angle, Reach = Uniform(0, 2 * np.pi, Count), SplashRadius * xp.sqrt(Uniform(0, 1, Count))
    Shift = xp.column_stack((Reach * xp.cos(Angle), Reach * xp.sin(Angle), xp.zeros(Count)))
    Splashing = xp.zeros(Count, bool)
    for Name in SplashKinds:
        Splashing |= Kind == Kinds.index(Name)
    Splashing &= Uniform(0, 1, Count) < SplashShare
    Aimed = Guessed + xp.repeat(xp.where(Splashing[:, None], Shift, 0.0), Targets, axis=0)[:, None]

    def Gather(Choices):
        Found = [Solve(Repeated, Path, Seen, Indices, Aim, Speeds) for Path, Seen, Aim in Choices]
        return (xp.concatenate([Angles.reshape(Count, Targets, 2) for Angles, _ in Found], axis=1),
                xp.concatenate([Good.reshape(Count, Targets) for _, Good in Found], axis=1))

    Solutions, Usable = Gather([(Path, Seen, Aim) for Path, Seen in ((Tracks, Alive), (Linear, Seeing))
                                for Aim in (BodyHeight, SplashHeight)])
    Body, Feet = Gather([(Aimed, Alive, BodyHeight)]), Gather([(Aimed, Alive, SplashHeight)])
    Low = Splashing[:, None]
    Cheats = xp.where(Low[..., None], Feet[0], Body[0])
    Possible = xp.where(Low, Feet[1], Body[1])
    return dict(View=Held, Views=Views, Ticks=xp.broadcast_to(Ticks, (Count, len(Ticks))), Launch=Launch,
                Solutions=Solutions, Usable=Usable, Aimed=Cheats, Aimable=Possible,
                Turn=Angular(Views[:, :-1], Views[:, 1:]).sum(1), Kind=Kind, Latency=Ping(Count))
