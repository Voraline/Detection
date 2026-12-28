import numpy as np

from detector.backend import Host
from detector.config import GunWeapons, LagTicks, TriggerGap, TriggerGroup, TriggerWindow
from detector.sim.trigger import TriggerBatch
from detector.training import Scores
from detector.trigger.features import Measure, TriggerFeatures


def Clean(Features):
    return Features


def Cheat(Features):
    return TriggerBatch(len(Features), True)


def ReportModes(Bundle):
    for Mode, Name in enumerate(("auto shoot", "legit delay")):
        Scored = Scores(Bundle["Model"], Host(TriggerBatch(4000, True, Mode)))
        print(f"  trigger {Name} caught: {(Scored > Bundle['Threshold']).mean():.1%}")


def TriggerShots(Source, Path):
    Users = {Key[0]: Key for Key in Source.Tracks}
    Shots, Last = [], {}
    for Tick, User, Victim, Weapon in sorted(Source.Hits):
        Previous, Last[User] = Last.get(User, -TriggerGap), Tick
        Key, Other = Users.get(User), Users.get(Victim)
        if Weapon not in GunWeapons or Tick - Previous < TriggerGap or Key is None or Other is None:
            continue
        Own, Target = Source.Tracks[Key], Source.Tracks[Other]
        Window = range(Tick - TriggerWindow + 1, Tick + 1)
        Past = range(Tick - TriggerWindow - LagTicks + 2, Tick + 1)
        if not all(At in Own and Own[At][2] for At in Window) or not all(At in Target for At in Past):
            continue
        Shots.append(dict(User=Key[1], Tick=Tick, File=Path,
                          View=np.array([Own[At][0] for At in Window]),
                          Position=np.array([Own[At][1] for At in Window]),
                          Victim=np.array([Target[At][1] for At in Past])))
    return Shots


def ScanTrigger(Bundle, Shots):
    print(f"\nTrigger: {len(Shots)} suspect shots")
    if Bundle is None or len(Shots) < 12:
        print("Skipped, needs a model and at least 12 separate hitscan hits")
        return None
    Miss, Speed = Measure(*(np.array([Shot[Key] for Shot in Shots]) for Key in ("View", "Position", "Victim")))
    Groups = max(len(Shots) // TriggerGroup, 1)
    Flagged = []
    for Part in np.array_split(np.arange(len(Shots)), Groups):
        Select = Part[np.arange(TriggerGroup) % len(Part)]
        Score = Scores(Bundle["Model"], TriggerFeatures(Miss[Select][None], Speed[Select][None]))[0]
        if Score > Bundle["Threshold"]:
            Flagged.append(Part)
    print(f"Suspect: {len(Flagged)}/{Groups} shot groups flagged")
    for Part in Flagged:
        First, Final = Shots[Part[0]], Shots[Part[-1]]
        print(f"  check ticks {First['Tick']}-{Final['Tick']} {First['File']}")
    return len(Flagged), Groups
