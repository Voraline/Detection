import shutil
import subprocess

import numpy as np
import xgboost

from detector.backend import Host, Training
from detector.config import (
    CheatsPerShot, EvaluationShots, FalsePositiveRate, LearningRate, MaxCheatRows, MaxCleanRows, MaxRounds, MaxTrees, MinGain, Patience,
    RoundScales, RoundShots, SimBatch, TargetAccuracy, TreeDepth
)


def Device():
    Found = shutil.which("nvidia-smi") and subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0
    return "cuda" if Found and xgboost.build_info().get("USE_CUDA") else "cpu"


def Pack(Model):
    return bytes(Model.save_raw("ubj"))


def Unpack(Raw):
    Model = xgboost.Booster()
    Model.load_model(bytearray(Raw))
    return Model


def Fit(Inputs, Labels, Trees, Seed):
    Weight = (Labels == 0).sum() / max((Labels == 1).sum(), 1)
    Settings = dict(objective="binary:logistic", tree_method="hist", device=Device(), max_depth=TreeDepth,
                    learning_rate=LearningRate, subsample=0.8, min_child_weight=5, gamma=0.1,
                    scale_pos_weight=float(Weight), seed=Seed)
    Model = xgboost.train(Settings, xgboost.DMatrix(Inputs, label=Labels), num_boost_round=Trees)
    Model.set_param({"device": "cpu"})
    return Model


def Scores(Model, Rows):
    return Model.inplace_predict(np.array(Rows, np.float32))


def Rows(Spec, Batch):
    _, Simulate, Features, Cheat = Spec
    return Host(Features(Batch)), Host(Cheat(Batch))


def Generate(Spec, Count, Keep=False):
    Clean, Cheat, Batches = [], [], []
    for Start in range(0, Count, SimBatch):
        Batch = Spec[1](min(SimBatch, Count - Start))
        First, Second = Rows(Spec, Batch)
        Clean.append(First)
        Cheat.append(Second)
        Batches.append(Batch)
    Result = np.concatenate(Clean).astype(np.float32), np.concatenate(Cheat).astype(np.float32)
    return (*Result, Batches) if Keep else Result


class Learner:
    def __init__(Self, Spec, Tune):
        Self.Spec, Self.Name = Spec, Spec[0]
        Self.TuneClean, Self.TuneCheat = Tune
        Self.Negatives, Self.Positives = None, None
        Self.Best = None
        Self.Mark, Self.Stale, Self.Done = 0.0, 0, False

    def Round(Self, Number):
        if Self.Done:
            return
        Scale = RoundScales.get(Self.Name, 1)
        Clean, Cheat = Generate(Self.Spec, RoundShots * Scale)
        for _ in range(0 if Self.Name == "Trigger" else CheatsPerShot - 1):
            Cheat = np.concatenate((Cheat, Generate(Self.Spec, RoundShots * Scale)[1]))
        if Self.Negatives is not None:
            Clean = np.concatenate((Self.Negatives, Clean))
            Cheat = np.concatenate((Self.Positives, Cheat))
        Self.Negatives, Self.Positives = Clean[-MaxCleanRows * Scale:], Cheat[-MaxCheatRows * Scale:]
        Labels = np.array([0] * len(Self.Negatives) + [1] * len(Self.Positives))
        Model = Fit(np.concatenate((Self.Negatives, Self.Positives)), Labels,
                    min(500 + 200 * Number, MaxTrees), Number)
        Threshold = np.quantile(Scores(Model, Self.TuneClean), 1 - FalsePositiveRate, method="higher")
        Caught = np.mean(Scores(Model, Self.TuneCheat) > Threshold)
        Wrong = np.mean(Scores(Model, Self.TuneClean) > Threshold)
        Accuracy = (Caught + 1 - Wrong) / 2
        print(f"  {Self.Name:10} accuracy {Accuracy:6.2%}  cheats caught {Caught:6.2%}  clean flagged {Wrong:.3%}",
              flush=True)
        if Self.Best is None or Accuracy > Self.Best[0]:
            Self.Best = (Accuracy, Model, Threshold, Number)
        if Accuracy > Self.Mark + MinGain:
            Self.Mark, Self.Stale = Accuracy, 0
        else:
            Self.Stale += 1
        Self.Done = Accuracy >= TargetAccuracy or Self.Stale >= Patience
        if Self.Done:
            print(f"  {Self.Name:10} finished, best was round {Self.Best[3]}", flush=True)


def Checkpoint(Learners, Save):
    Save([dict(Model=Pack(Item.Best[1]), Threshold=float(Item.Best[2]), Accuracy=float(Item.Best[0]))
          for Item in Learners])


def Train(Specs, Save):
    Training().random.seed(0)
    print(f"Simulating on {Training().__name__}, fitting on {Device()}", flush=True)
    Learners = [Learner(Spec, Generate(Spec, EvaluationShots)) for Spec in Specs]
    Tests = [Generate(Spec, EvaluationShots, Keep=True) for Spec in Specs]
    for Number in range(1, MaxRounds + 1):
        print(f"\nRound {Number}/{MaxRounds}", flush=True)
        for Item in Learners:
            Item.Round(Number)
        Checkpoint(Learners, Save)
        print("  checkpoint saved", flush=True)
        if all(Item.Done for Item in Learners):
            break
    print("\nFinal test on unseen simulated shots")
    Bundles = []
    for Item, (Clean, Cheat, Batches) in zip(Learners, Tests):
        _, Model, Threshold, Number = Item.Best
        print(f"  {Item.Name:10} best checkpoint: round {Number}")
        Wrong = np.mean(Scores(Model, Clean) > Threshold)
        Caught = np.mean(Scores(Model, Cheat) > Threshold)
        Accuracy = (Caught + 1 - Wrong) / 2
        Status = "reached" if Accuracy >= TargetAccuracy else "NOT reached"
        print(f"  {Item.Name:10} accuracy {Accuracy:.2%}, cheats caught {Caught:.2%}, "
              f"clean flagged {Wrong:.3%}, target {Status}")
        Bundles.append(dict(Model=Model, Threshold=float(Threshold), Accuracy=float(Accuracy), Test=Batches))
    return Bundles
