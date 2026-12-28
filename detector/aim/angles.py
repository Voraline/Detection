import numpy as np

from detector.backend import Module
from detector.config import PitchStep, YawStep


def Wrap(Delta):
    return (Delta + 180) % 360 - 180


def Offsets(First, Second):
    xp = Module(First)
    Delta = Wrap(Second - First)
    return xp.stack((Delta[..., 0], Delta[..., 1] * xp.cos(xp.radians(First[..., 0]))), axis=-1)


def Angular(First, Second):
    return Module(First).linalg.norm(Offsets(First, Second), axis=-1)


def Look(Vector):
    xp = Module(Vector)
    Flat = xp.hypot(Vector[..., 0], Vector[..., 1])
    return xp.stack((-xp.degrees(xp.arctan2(Vector[..., 2], Flat)),
                     xp.degrees(xp.arctan2(Vector[..., 1], Vector[..., 0]))), axis=-1)


def Quantise(View):
    xp = Module(View)
    return xp.stack((xp.round(xp.clip(View[..., 0], -89, 89) / PitchStep) * PitchStep,
                     xp.round(View[..., 1] / YawStep) * YawStep), axis=-1)


def LaunchAngle(Velocity, Rotation):
    if np.linalg.norm(Velocity) < 300:
        return np.array(Rotation[:2], float)
    return Look(np.array(Velocity, float))
