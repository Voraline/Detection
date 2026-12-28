import numpy as np

from detector.aim.ballistics import Deviation
from detector.config import Kinds
from detector.projectile.features import Pack, ProjectileFeatures, SimulateAimbot
from detector.training import Scores


def Clean(Batch):
    return ProjectileFeatures(Batch, Batch["Launch"])


def Cheat(Batch):
    Launch, Possible = SimulateAimbot(Batch)
    return ProjectileFeatures(Batch, Launch)[Possible]


def ScanProjectile(Bundle, Shots):
    print(f"\nProjectile: {len(Shots)} suspect shots")
    if Bundle is None or not Shots:
        print("Skipped, no model or no shots")
        return None
    Batch = Pack(Shots)
    Result = Scores(Bundle["Model"], ProjectileFeatures(Batch, Batch["Launch"]))
    print(f"Suspect: {(Result > Bundle['Threshold']).sum()}/{len(Shots)} shots flagged")
    for Shot, Score in zip(Shots, Result):
        if Score > Bundle["Threshold"]:
            Off = Deviation(Shot["Views"][None], Shot["Launch"][None, None], np.array([Kinds.index(Shot["Kind"])]))[0].min()
            print(f"  check tick {Shot['Tick']} ({Shot['Kind']}, {Off:.1f} deg off view) {Shot['File']}")
    return int((Result > Bundle['Threshold']).sum()), len(Shots)
