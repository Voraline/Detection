import numpy as np

from detector.aim.angles import Quantise
from detector.aim.ballistics import Deviation, Lift, Table
from detector.backend import Training
from detector.config import Kinds
from detector.projectile.features import Pack, ProjectileFeatures, SimulateAimbot
from detector.training import Scores


def Clean(Batch):
    return ProjectileFeatures(Batch, Batch["Launch"])


def Cheat(Batch):
    xp = Training()
    Launch, Possible = SimulateAimbot(Batch)
    Thrown = xp.zeros(len(Launch), bool)
    for Name in ("Jar", "Cleaver", "Ball"):
        Thrown |= Batch["Kind"] == Kinds.index(Name)
    Shown = Thrown & (xp.random.uniform(size=len(Launch)) < 0.7)
    Aim = Launch.copy()
    Aim[:, 0] -= Lift(Batch["Kind"], Table(Launch, 0)[Batch["Kind"]])
    Views = xp.where((Shown[:, None] & (Batch["Ticks"] == 0))[..., None], Quantise(Aim)[:, None], Batch["Views"])
    View = xp.where(Shown[:, None], Quantise(Aim), Batch["View"])
    return ProjectileFeatures({**Batch, "Views": Views, "View": View}, Launch)[Possible]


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
