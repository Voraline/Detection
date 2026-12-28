import numpy as np

from detector.aim.angles import Look, Quantise
from detector.backend import Training
from detector.config import (
    EyeHeight, HullRadius, LagTicks, TickInterval, TriggerChunk, TriggerGroup, TriggerWindow
)
from detector.sim.common import Degrade, Delay, Movement, Normal, Uniform
from detector.trigger.features import Capsule, Measure, TriggerFeatures

Length, Fire = 132, 92


def Chunk(Groups, Cheating, Mode):
    xp = Training()
    Count = Groups * TriggerGroup

    def Player(Low, High):
        return xp.repeat(Uniform(Low, High, Groups), TriggerGroup)

    Lag = xp.clip(xp.repeat(Delay(Groups), TriggerGroup) + xp.round(0.6 * Normal(Count)).astype(int), 0, LagTicks - 1)
    Own, Other = Movement(Count, Length), Movement(Count, Length)
    Eye = Own + xp.array([0, 0, EyeHeight])
    Point = xp.column_stack((5 * Normal(Count), 5 * Normal(Count), Uniform(25, 70, Count)))
    Size = xp.degrees(xp.arctan2(HullRadius, xp.linalg.norm(Other[:, Fire] - Eye[:, Fire], axis=-1)))
    Ticks = xp.arange(Length)[None]
    Arrive = Fire - Uniform(0, 14, Count)
    Duration = Player(4, 18) * Uniform(0.6, 1.5, Count)
    Part = xp.clip((Ticks - (Arrive - Duration)[:, None]) / Duration[:, None], 0, 1.6)
    Sweep = Uniform(0, 1, Count) < Player(0.1, 0.7)
    Part = xp.where(Sweep[:, None], Part, xp.minimum(Part, 1))
    Heading = Uniform(0, 2 * np.pi, Count)
    Axis = xp.column_stack((0.5 * xp.sin(Heading), xp.cos(Heading)))
    Far = Size * xp.exp(Uniform(np.log(1.5), np.log(12), Count))
    Ease = xp.where(Part <= 1, Part * Part * (3 - 2 * Part), Part)
    Path = (Far[:, None] * (1 - Ease))[..., None] * Axis[:, None]
    Wobble = (Player(0.05, 0.9)[:, None] * Size[:, None])[..., None]
    Phase = Uniform(0, 2 * np.pi, (Count, 1, 2))
    Rate = Uniform(0.1, 0.7, (Count, 1, 2))
    Error = Path + Wobble * xp.sin(Ticks[..., None] * Rate + Phase) + 0.1 * Normal((Count, Length, 2))

    Lags = xp.clip(Ticks - Lag[:, None], 0, Length - 1)
    Seen = Other[xp.arange(Count)[:, None], Lags]
    View = Look(Seen + Point[:, None] - Eye) + Error
    Distance = Capsule(Quantise(View), Seen - Eye)
    Offset = xp.hypot(Error[..., 0], Error[..., 1])

    Start = xp.clip((Arrive - Duration).astype(int), TriggerWindow, Length - 1)
    Inside = (Distance <= 0.8) & (Ticks >= Start[:, None])
    First = xp.where(Inside.any(1), Inside.argmax(1), Fire)
    Human = xp.round(xp.clip(Player(-1, 9) + Player(1, 7) * Normal(Count), -1, 24)).astype(int)
    Chosen = First + Human
    if Cheating:
        Skill = Player(0, 1)
        Degrees = xp.maximum(1.1 * (1.5 - 0.8 * Skill), 0.45 * Size)
        Legit = Player(0, 1) < 0.5 if Mode is None else xp.full(Count, Mode == 1)
        Limit = xp.where(Legit, Degrees, Player(0.6, 1.0))
        Wait = xp.where(Legit, xp.round(Player(0.0, 0.12) * Uniform(0.7, 1.4, Count) / TickInterval), 0).astype(int)
        Ready = (xp.where(Legit[:, None], Offset, Distance) <= Limit[:, None]) & (Ticks >= Start[:, None])
        Entry = xp.where(Ready.any(1), Ready.argmax(1), Fire)
        Used = Uniform(0, 1, Count) < Player(0.6, 1.0)
        Chosen = xp.where(Used, Entry + Wait, Chosen)
    Chosen = xp.clip(Chosen, TriggerWindow + LagTicks - 1, Length - 1)

    View = Degrade(Quantise(View))
    Rows = xp.arange(Count)[:, None]
    Window = Chosen[:, None] + xp.arange(1 - TriggerWindow, 1)[None]
    Victim = Chosen[:, None] + xp.arange(2 - TriggerWindow - LagTicks, 1)[None]
    Miss, Speed = Measure(View[Rows, Window], Own[Rows, Window], Other[Rows, Victim])

    Unique = Uniform(12, TriggerGroup + 1, Groups).astype(int)
    Repeat = xp.arange(TriggerGroup)[None] % Unique[:, None]
    Select = (xp.arange(Groups)[:, None] * TriggerGroup + Repeat).ravel()
    Shape = (Groups, TriggerGroup, TriggerWindow)
    return TriggerFeatures(Miss[Select].reshape(*Shape, LagTicks), Speed[Select].reshape(Shape))


def TriggerBatch(Count, Cheating=False, Mode=None):
    xp = Training()
    return xp.concatenate([Chunk(min(TriggerChunk, Count - Start), Cheating, Mode)
                           for Start in range(0, Count, TriggerChunk)])
