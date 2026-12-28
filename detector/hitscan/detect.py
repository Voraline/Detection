from detector.backend import Host, Training
from detector.config import FovBuckets
from detector.hitscan.features import HitscanFeatures, Pack, SimulateSilentAim
from detector.training import Scores


def Cheat(Batch):
    xp = Training()
    Fov = xp.exp(xp.random.uniform(0, float(xp.log(180.0)), len(Batch["Window"])))
    return HitscanFeatures(SimulateSilentAim(Batch, Fov))


def ReportFov(Bundle):
    xp = Training()
    Batch = Bundle.pop("Test")[0]
    for Low, High in FovBuckets:
        Fov = xp.random.uniform(Low, High, len(Batch["Window"]))
        Rows = Host(HitscanFeatures(SimulateSilentAim(Batch, Fov)))
        print(f"  fov {Low}-{High} caught: {(Scores(Bundle['Model'], Rows) > Bundle['Threshold']).mean():.1%}")


def ScanHitscan(Bundle, Shots):
    print(f"\nHitscan: {len(Shots)} suspect shots")
    if Bundle is None or not Shots:
        print("Skipped, no model or no shots")
        return None
    Result = Scores(Bundle["Model"], HitscanFeatures(Pack(Shots)))
    print(f"Suspect: {(Result > Bundle['Threshold']).sum()}/{len(Shots)} shots flagged")
    for Shot, Score in zip(Shots, Result):
        if Score > Bundle["Threshold"]:
            print(f"  check tick {Shot['Tick']} {Shot['File']}")
    return int((Result > Bundle['Threshold']).sum()), len(Shots)
