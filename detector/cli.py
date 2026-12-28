import argparse

import joblib

from detector.conclusion import Conclude
from detector.backend import Require
from detector.demo.parser import Demo
from detector.hitscan.detect import Cheat as HitscanCheat, ReportFov, ScanHitscan
from detector.hitscan.features import HitscanFeatures
from detector.hitscan.shots import HitscanShots
from detector.projectile.detect import Cheat as ProjectileCheat, Clean, ScanProjectile
from detector.projectile.shots import ProjectileShots
from detector.sim.hitscan import HitscanBatch
from detector.sim.projectile import ProjectileBatch
from detector.sim.trigger import TriggerBatch
from detector.training import Train, Unpack
from detector.trigger.detect import Cheat as TriggerCheat, Clean as TriggerClean, ReportModes, ScanTrigger, TriggerShots


def Load(Paths):
    Hitscan, Projectile, Trigger = [], [], []
    for Number, Path in enumerate(Paths, 1):
        print(f"[{Number}/{len(Paths)}] parsing {Path}", flush=True)
        Source = Demo(Path)
        Hitscan += HitscanShots(Source, Path)
        Projectile += ProjectileShots(Source, Path)
        Trigger += TriggerShots(Source, Path)
    return Hitscan, Projectile, Trigger


def Main():
    Parser = argparse.ArgumentParser(prog="Detection.py")
    Commands = Parser.add_subparsers(dest="Command", required=True)
    Training = Commands.add_parser("train")
    Training.add_argument("--model", default="model.joblib")
    Scanning = Commands.add_parser("scan")
    Scanning.add_argument("Suspect")
    Scanning.add_argument("Demos", nargs="+")
    Scanning.add_argument("--model", default="model.joblib")
    Options = Parser.parse_args()
    if Options.Command == "train":
        Require()
        Hitscan, _, Trigger = Train([("Hitscan", HitscanBatch, HitscanFeatures, HitscanCheat),
                            ("Projectile", ProjectileBatch, Clean, ProjectileCheat),
                            ("Trigger", TriggerBatch, TriggerClean, TriggerCheat)],
                                    lambda Bundles: joblib.dump(dict(zip(("Hitscan", "Projectile", "Trigger"), Bundles)),
                                                                Options.model, compress=3))
        ReportFov(Hitscan)
        ReportModes(Trigger)
        print(f"\nSaved {Options.model}")
        return
    Bundle = joblib.load(Options.model)
    for Part in Bundle.values():
        Part["Model"] = Unpack(Part["Model"])
    Hitscan, Projectile, Trigger = Load(Options.Demos)
    Aimbot = ScanHitscan(Bundle["Hitscan"], [Shot for Shot in Hitscan if Shot["User"] == Options.Suspect])
    Projectiles = ScanProjectile(Bundle["Projectile"], [Shot for Shot in Projectile if Shot["User"] == Options.Suspect])
    Triggers = ScanTrigger(Bundle.get("Trigger"), [Shot for Shot in Trigger if Shot["User"] == Options.Suspect])
    Conclude([("Silent aim", "shots", Aimbot), ("Projectile", "shots", Projectiles),
              ("Triggerbot", "groups", Triggers)])
