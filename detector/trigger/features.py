from detector.aim.angles import Angular, Look, Wrap
from detector.backend import Module
from detector.config import EyeHeight, HitHeights, HullRadius, LagTicks, TriggerGroup, TriggerWindow


def Capsule(View, Relative):
    xp = Module(View)
    Low, High = (Look(Relative + xp.array([0, 0, Height])) for Height in (HitHeights[0], HitHeights[-1]))
    Pitch = View[..., 0] - xp.clip(View[..., 0], High[..., 0], Low[..., 0])
    Yaw = Wrap(Low[..., 1] - View[..., 1]) * xp.cos(xp.radians(View[..., 0]))
    Middle = Relative + xp.array([0, 0, HitHeights[1]])
    Size = xp.degrees(xp.arctan2(HullRadius, xp.linalg.norm(Middle, axis=-1)))
    return xp.hypot(Pitch, Yaw) / Size


def Measure(View, Eye, Victim):
    xp = Module(View)
    Index = xp.arange(TriggerWindow)[:, None] + (LagTicks - 1) - xp.arange(LagTicks)[None]
    Relative = Victim[:, Index] - (Eye[:, :, None] + xp.array([0, 0, EyeHeight]))
    Miss = Capsule(View[:, :, None], Relative)
    Turn = Angular(View[:, :-1], View[:, 1:])
    Speed = xp.concatenate((Turn[:, :1], Turn), axis=1)
    return xp.minimum(Miss, 20).astype(xp.float32), Speed.astype(xp.float32)


def Summary(Values):
    xp = Module(Values)
    Ordered = xp.sort(Values, axis=1)
    Count = Values.shape[1]
    return [Values.mean(1), Values.std(1), *(Ordered[:, int(Count * Part)] for Part in (0.1, 0.25, 0.5, 0.75, 0.9))]


def TriggerFeatures(Miss, Speed):
    xp = Module(Miss)
    Groups = len(Miss)
    Lag = xp.median(Miss[:, :, -1], axis=1).argmin(1)
    Near = xp.clip(Lag[:, None] + xp.arange(-2, 3)[None], 0, LagTicks - 1)
    Rows = xp.arange(Groups)[:, None, None]
    Shots = xp.arange(TriggerGroup)[None, :, None]
    Pick = Miss[:, :, -1][Rows, Shots, Near[:, None]].argmin(2)
    Chosen = Near[xp.arange(Groups)[:, None], Pick]
    Series = Miss[Rows, Shots, xp.arange(TriggerWindow)[None, None], Chosen[:, :, None]]
    Columns = [Lag]
    for Limit in (0.5, 0.8, 1.2, 2.0):
        Dwell = xp.cumprod((Series[:, :, ::-1] <= Limit).astype(xp.int8), axis=2, dtype=xp.int16).sum(2)
        Columns += Summary(Dwell.astype(xp.float32))
        Columns += [(Dwell == Ticks).mean(1) for Ticks in range(7)]
    for Back in (0, 1, 2, 3, 5, 8):
        Columns += Summary(Series[:, :, -1 - Back])
        Columns += Summary(Speed[:, :, -1 - Back])
    Columns += Summary(Speed[:, :, -1] / (Speed[:, :, -9:-1].mean(2) + 0.05))
    return xp.column_stack(Columns)
