import numpy as np

from detector.aim.angles import Look
from detector.backend import Module
from detector.config import Kinds, Projectiles, TickInterval, TraceRange


def Basis(Angle):
    xp = Module(Angle)
    Pitch, Yaw = xp.radians(Angle[..., 0]), xp.radians(Angle[..., 1])
    SP, CP, SY, CY = xp.sin(Pitch), xp.cos(Pitch), xp.sin(Yaw), xp.cos(Yaw)
    return (xp.stack((CP * CY, CP * SY, -SP), axis=-1), xp.stack((SY, -CY, xp.zeros_like(SY)), axis=-1),
            xp.stack((SP * CY, SP * SY, CP), axis=-1))


def Table(Like, Column):
    return Module(Like).array([Projectiles[Name][Column] for Name in Kinds])


def Lift(Kind, Speed):
    xp = Module(Speed)
    Thrown = (Kind == Kinds.index("Grenade")) | (Kind == Kinds.index("Jar"))
    Tossed = (Kind == Kinds.index("Cleaver")) | (Kind == Kinds.index("Ball"))
    Angle = xp.degrees(xp.arcsin(xp.clip(200 / xp.maximum(Speed, 1), 0, 0.9)))
    return xp.where(Thrown, Angle, xp.where(Tossed, float(np.degrees(np.arctan(0.1))), 0.0))


def Gravity(Kind, Speed):
    xp = Module(Speed)
    Base = Table(Speed, 1)[Kind]
    Charged = 800 * (0.5 - 0.4 * xp.clip((Speed - 1800) / 800, 0, 1))
    Result = xp.where(Kind == Kinds.index("Arrow"), Charged, Base)
    return xp.where(Kind == Kinds.index("Flare"), Base * Speed / 2000, Result)


def Deviation(Views, Launch, Kind):
    xp = Module(Views)
    Forward, Right, Up = Basis(Views)
    Direction = Basis(Launch)[0]
    Along = (Forward * Direction).sum(-1)
    Safe = xp.maximum(Along, 0.5)
    Point = xp.stack(((Right * Direction).sum(-1) / Safe, (Up * Direction).sum(-1) / Safe), axis=-1)
    Best = xp.full(Point.shape, 1e3)
    Length = xp.full(Point.shape[:-1], 1e6)
    Reach = Table(Views, 2)[Kind][..., None]
    Sides, Ups = Table(Views, 3)[Kind], Table(Views, 4)[Kind]
    for Side in range(Sides.shape[-1]):
        for Height in range(Ups.shape[-1]):
            Offset2 = xp.stack((Sides[..., Side], Ups[..., Height]), axis=-1)
            Start, End = (-Offset2 / (Distance - Reach) for Distance in TraceRange)
            Start, End = Start[..., None, :], End[..., None, :]
            Line = End - Start
            Part = xp.clip(((Point - Start) * Line).sum(-1) / xp.maximum((Line * Line).sum(-1), 1e-12), 0, 1)
            Offset = Point - Start - Part[..., None] * Line
            Size = (Offset * Offset).sum(-1)
            Best = xp.where((Size < Length)[..., None], Offset, Best)
            Length = xp.minimum(Size, Length)
    Behind = xp.degrees(xp.arccos(xp.clip(Along, -1, 1)))
    Angles = xp.where(Along < 0.5, Behind, xp.degrees(xp.arctan(xp.sqrt(Length))))
    Vectors = xp.where((Along < 0.5)[..., None], Behind[..., None], xp.degrees(xp.arctan(xp.abs(Best))))
    return Angles, Vectors


def Ballistic(Range, Height, Speed, Gravity):
    xp = Module(Range)
    Flat = xp.hypot(Range, Height) / Speed
    Root = Speed**4 - Gravity * (Gravity * Range**2 + 2 * Height * Speed**2)
    Total = Speed**2 - Gravity * Height + xp.sqrt(xp.maximum(Root, 0))
    Curved = xp.sqrt(2 * (Range**2 + Height**2) / xp.maximum(Total, 1))
    Time = xp.where(Gravity == 0, Flat, Curved)
    Valid = (Gravity == 0) | ((Root >= 0) & (Total > 0))
    return xp.arctan2(Height + 0.5 * Gravity * Time**2, Range), Time, Valid


def Solve(Eye, Track, Present, Kind, Height, Measured=None, Base=3):
    xp = Module(Eye)
    Speed = Table(Eye, 0)[Kind]
    if Measured is not None:
        Speed = xp.where(Measured > 300, Measured, Speed)
    Pull = Gravity(Kind, Speed)
    Sides, Ups, Reach = Table(Eye, 3)[Kind, 0], Table(Eye, 4)[Kind, 0], Table(Eye, 2)[Kind]
    Rows = xp.arange(len(Eye))
    Start, Time, Valid = Eye, xp.zeros(len(Eye)), xp.ones(len(Eye), bool)
    for _ in range(3):
        Later = xp.round(Time / TickInterval).astype(int) + Base
        Chosen, Found = xp.zeros(len(Eye), int), xp.zeros(len(Eye), bool)
        for Step in (0, -1, 1, -2, 2, -3, 3):
            At = xp.clip(Later + Step, 0, Track.shape[1] - 1)
            Take = ~Found & Present[Rows, At] & (Later + Step < Track.shape[1])
            Chosen, Found = xp.where(Take, At, Chosen), Found | Take
        Vector = Track[Rows, Chosen] - Start
        Vector[:, 2] += Height
        Pitch, Time, Reachable = Ballistic(xp.hypot(Vector[:, 0], Vector[:, 1]), Vector[:, 2], Speed, Pull)
        Angle = xp.stack((-xp.degrees(Pitch), Look(Vector)[:, 1]), axis=-1)
        Valid = Valid & Found & Reachable
        Forward, Right, Up = Basis(Angle)
        Start = Eye + Reach[:, None] * Forward + Sides[:, None] * Right + Ups[:, None] * Up
    Angle[:, 0] += Lift(Kind, Speed)
    return Angle, Valid


def Extrapolate(Track, Present, Base=3):
    xp = Module(Track)
    Known = Present[:, 0] & Present[:, Base]
    Origin = Track[:, Base]
    Velocity = xp.where(Known[:, None], (Origin - Track[:, 0]) / (Base * TickInterval), 0.0)
    Time = (xp.arange(Track.shape[1]) - Base)[None] * TickInterval
    Result = Origin[:, None] + Velocity[:, None] * xp.maximum(Time, 0)[..., None]
    Falling = xp.abs(Velocity[:, 2:3]) > 20
    Height = Result[..., 2] - xp.where(Falling, 400 * xp.maximum(Time, 0) ** 2, 0.0)
    Result[..., 2] = xp.maximum(Height, Origin[:, 2:3] - 150)
    Result[:, :Base] = Track[:, :Base]
    return Result, xp.broadcast_to(Present[:, Base:Base + 1], Present.shape)
