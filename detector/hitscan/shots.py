import numpy as np

from detector.config import EyeHeight, Half, HitHeights, HullRadius, LagTicks, MaxGap, Search


def Cut(Track, Ticks, Index):
    if Index - Half - Search < 0 or Index + Half + Search >= len(Ticks):
        return None
    Chosen = Ticks[Index - Half:Index + Half]
    if not all(Track[Tick][2] for Tick in Chosen) or np.diff(Chosen).max() > MaxGap:
        return None
    return np.array([Track[Tick][0] for Tick in Chosen])


def Bearings(Eye, Victim, Tick):
    Angles, Radii = [], []
    for Past in range(Tick, Tick - LagTicks, -1):
        if Past not in Victim:
            continue
        Vectors = Victim[Past][1] + np.array([[0, 0, Height] for Height in HitHeights]) - Eye
        Flat = np.hypot(Vectors[:, 0], Vectors[:, 1])
        Angles.append(np.stack((-np.degrees(np.arctan2(Vectors[:, 2], Flat)),
                                np.degrees(np.arctan2(Vectors[:, 1], Vectors[:, 0]))), axis=1))
        Radii.append(np.degrees(np.arctan2(HullRadius, np.linalg.norm(Vectors, axis=1))))
    if not Angles:
        return None
    return np.array(Angles), np.array(Radii)


def HitscanShots(Source, Path):
    Result = []
    Users = {Key[0]: Key for Key in Source.Tracks}
    for Tick, User, Victim, Weapon in sorted(Source.Hits):
        Key, Other = Users.get(User), Users.get(Victim)
        if Key is None or Other is None or Tick not in Source.Tracks[Key]:
            continue
        Ticks = sorted(Source.Tracks[Key])
        Window = Cut(Source.Tracks[Key], Ticks, Ticks.index(Tick))
        if Window is None:
            continue
        Eye = Source.Tracks[Key][Tick][1] + [0, 0, EyeHeight]
        Target = Bearings(Eye, Source.Tracks[Other], Tick)
        if Target is None:
            continue
        Result.append(dict(Window=Window, Angles=Target[0], Radii=Target[1], Weapon=Weapon,
                           User=Key[1], Tick=Tick, File=Path))
    return Result
