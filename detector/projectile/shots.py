import collections
import numpy as np

from detector.aim.angles import Angular
from detector.aim.ballistics import Extrapolate, Lift, Solve
from detector.config import BodyHeight, EyeHeight, Flight, Kinds, Projectiles, SplashHeight


def Solutions(Eye, Others, Tick, Kind, Speed):
    if not Others:
        return []
    Positions = np.zeros((len(Others), Flight, 3))
    Present = np.zeros((len(Others), Flight), bool)
    for Row, Track in enumerate(Others):
        for At in range(Flight):
            if Tick - 3 + At in Track:
                Positions[Row, At], Present[Row, At] = Track[Tick - 3 + At][1], True
    Eyes = np.repeat(Eye[None], len(Others), axis=0)
    Indices = np.full(len(Others), Kinds.index(Kind))
    Speeds = np.full(len(Others), Speed)
    Result = []
    for Path, Seen in ((Positions, Present), Extrapolate(Positions, Present)):
        for Height in (BodyHeight, SplashHeight):
            Angles, Valid = Solve(Eyes, Path, Seen, Indices, Height, Speeds)
            Result += list(Angles[Valid])
    return Result


def ProjectileShots(Source, Path):
    Tracks = collections.defaultdict(dict)
    for (_, Identity), Track in Source.Tracks.items():
        Tracks[Identity].update({Tick: Entry for Tick, Entry in Track.items() if Entry[2]})
    Shots = []
    for Tick, Kind, Position, Launch, Speed in Source.Launches:
        Near = []
        for User, Track in Tracks.items():
            Seen = [Other for Other in range(Tick - 3, Tick + 1) if Other in Track]
            if Seen:
                Near.append((np.linalg.norm(Track[Seen[-1]][1] + [0, 0, 60] - Position), User))
        if not Near or min(Near)[0] > 120:
            continue
        User = min(Near)[1]
        if Speed <= 300:
            Speed = Projectiles[Kind][0]
        Launch = Launch + [float(Lift(np.array(Kinds.index(Kind)), np.array(Speed))), 0.0]
        Track = Tracks[User]
        Seen = [Other for Other in range(Tick - 8, Tick + 5) if Other in Track]
        At = min(Seen, key=lambda Other: Angular(Track[Other][0], Launch))
        View, Eye = Track[At][0], Track[At][1] + [0, 0, EyeHeight]
        Turn = sum(Angular(Track[First][0], Track[Second][0]) for First, Second in zip(Seen, Seen[1:]))
        Others = [Other for Name, Other in Tracks.items() if Name != User and Other]
        Shots.append(dict(User=User, Kind=Kind, Tick=Tick, View=View, Launch=Launch, Turn=float(Turn),
                          Views=np.array([Track[Other][0] for Other in Seen]),
                          Ticks=np.array([Other - Tick for Other in Seen]),
                          Solutions=Solutions(Eye, Others, Tick, Kind, Speed), File=Path))
    return Shots
