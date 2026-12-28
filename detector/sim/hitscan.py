import numpy as np

from detector.aim.angles import Look, Quantise
from detector.backend import Training
from detector.config import EyeHeight, Half, HitHeights, HullRadius, LagTicks, Profiles
from detector.sim.common import Arrivals, Delay, Latest, Flick, Follow, Movement, Normal, Ping, Uniform


def HitscanBatch(Count):
    xp = Training()
    Past = LagTicks + 8
    Length = Past + 2 * Half
    Shot = Past + Half
    Own, Other = Movement(Count, Length), Movement(Count, Length)
    Shares = xp.cumsum(xp.array([Profile[1] for Profile in Profiles]))
    Group = xp.minimum((Uniform(0, 1, Count)[:, None] > Shares[None]).sum(1), len(Profiles) - 1)

    def Column(Index, End):
        return xp.array([Profile[Index][End] for Profile in Profiles], float)[Group]

    def Within(Index):
        return Column(Index, 0) + (Column(Index, 1) - Column(Index, 0)) * Uniform(0, 1, Count)

    Heading, Range = Uniform(0, 2 * np.pi, Count), Within(2)
    Beside = xp.column_stack((Range * xp.cos(Heading), Range * xp.sin(Heading), xp.zeros(Count)))
    Damping = xp.where(Range < 100, 0.15, 1.0)[:, None, None]
    Other = Own[:, Shot:Shot + 1] + Beside[:, None] + Damping * (Other - Other[:, Shot:Shot + 1])
    Weapon = xp.zeros(Count, int)
    for Index, Profile in enumerate(Profiles):
        Ids = xp.array(Profile[0])
        Weapon = xp.where(Group == Index, Ids[Uniform(0, len(Profile[0]), Count).astype(int)], Weapon)
    Eye = Own + xp.array([0, 0, EyeHeight])
    View = Follow(Look(Other - Own))
    Rows = xp.arange(Count)
    Latency = Ping(Count)
    Seen = xp.clip(Shot - Delay(Count, Latency), Shot - LagTicks + 1, Shot)
    Point = Other[Rows, Seen] + xp.column_stack((7 * Normal(Count), 7 * Normal(Count), Within(5)))
    Goal = Look(Point - Eye[:, Shot]) + Normal((Count, 2)) * Within(3)[:, None]
    Commands = Quantise(Flick(View, Shot, Goal, Within(4).astype(int)))[:, Past:]
    # the demo window is centred on the tick the server ran the firing command
    Late = Arrivals(Count, 2 * Half, Latency)
    Ticks = xp.arange(2 * Half)[None] + Late[:, Half:Half + 1]
    Source = Latest(Late, Ticks)
    Lags = Shot - xp.arange(LagTicks)
    Heights = xp.array([[0, 0, Height] for Height in HitHeights])
    Vectors = Other[:, Lags, None] + Heights - Eye[:, Shot, None, None]
    return dict(Window=Commands[Rows[:, None], Source], Commands=Commands, Source=Source, Angles=Look(Vectors),
                Radii=xp.degrees(xp.arctan2(HullRadius, xp.linalg.norm(Vectors, axis=-1))),
                Weapon=Weapon)
