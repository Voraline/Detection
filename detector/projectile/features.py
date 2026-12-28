import numpy as np

from detector.aim.angles import Angular, Offsets
from detector.aim.ballistics import Deviation
from detector.backend import Module
from detector.config import Kinds

ViewSlots = 13


def Pack(Shots):
    Width = max(max(len(Shot["Solutions"]) for Shot in Shots), 1)
    Views = np.array([[Shot["Views"][min(At, len(Shot["Views"]) - 1)] for At in range(ViewSlots)] for Shot in Shots])
    Ticks = np.full((len(Shots), ViewSlots), 99)
    Solutions = np.zeros((len(Shots), Width, 2))
    Usable = np.zeros((len(Shots), Width), bool)
    for Row, Shot in enumerate(Shots):
        Ticks[Row, :len(Shot["Ticks"])] = Shot["Ticks"]
        if Shot["Solutions"]:
            Solutions[Row, :len(Shot["Solutions"])] = Shot["Solutions"]
            Usable[Row, :len(Shot["Solutions"])] = True
    return dict(View=np.array([Shot["View"] for Shot in Shots]), Views=Views, Ticks=Ticks,
                Launch=np.array([Shot["Launch"] for Shot in Shots]), Solutions=Solutions, Usable=Usable,
                Turn=np.array([Shot["Turn"] for Shot in Shots]),
                Kind=np.array([Kinds.index(Shot["Kind"]) for Shot in Shots]))


def ProjectileFeatures(Batch, Launch):
    View, Views, Ticks = Batch["View"], Batch["Views"], Batch["Ticks"]
    xp = Module(View)
    Rows = xp.arange(len(View))
    Away = xp.where(Batch["Usable"], Angular(Launch[:, None], Batch["Solutions"]), 1e9)
    Pick = Away.argmin(1)
    Best = xp.where(Batch["Usable"].any(1)[:, None], Batch["Solutions"][Rows, Pick], View)
    Angles, Vectors = Deviation(Views, Launch[:, None], Batch["Kind"])
    Present = Ticks < 99
    Angles = xp.where(Present, Angles, 180.0)
    Closest = Angles.argmin(1)
    Lowest = Angles[Rows, Closest]
    Windows = [xp.where(xp.abs(Ticks) <= Size, Angles, 180.0).min(1) for Size in (0, 1, 2, 4)]
    Before = xp.where(Ticks < 0, Angles, 180.0).min(1)
    After = xp.where((Ticks > 0) & Present, Angles, 180.0).min(1)
    Turns = xp.where(Present[:, 1:], Angular(Views[:, :-1], Views[:, 1:]), 0).max(1)
    Aimed = Angular(View, Best)
    return xp.column_stack([xp.abs(Vectors[Rows, Closest]), Lowest, *Windows, Before, After,
                            Lowest / (Turns + 0.25), Turns, xp.abs(Offsets(View, Launch)), Angular(Launch, Best),
                            Aimed, Aimed - Angular(Launch, Best), Batch["Turn"], Batch["Kind"]])


def SimulateAimbot(Batch):
    # choked silent aim: the server-side view never shows the launch angle, so Views stay untouched
    View = Batch["View"]
    xp = Module(View)
    Away = Angular(View[:, None], Batch["Aimed"])
    Away = xp.where(Batch["Aimable"] & (Away >= 1), Away, 1e9)
    Order = xp.argsort(Away, axis=1)
    Count = (Away < 1e9).sum(1)
    Rank = (Count * xp.random.uniform(size=len(View)) ** 2).astype(int)
    Rows = xp.arange(len(View))
    # Unibox predicts the target ahead by the cheater's latency, so its error grows with ping
    Scale = xp.random.uniform(0.05, 1.0, (len(View), 1)) * (1 + Batch["Latency"][:, None] / 150)
    Noise = xp.random.normal(size=(len(View), 2)) * Scale
    return Batch["Aimed"][Rows, Order[Rows, Rank]] + Noise, Count > 0
