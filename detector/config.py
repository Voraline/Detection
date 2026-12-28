Credits = (
    "Projectile aim math ported from Unibox (https://github.com/GatoPotato658/Unibox), MIT with attribution, "
    "Copyright (c) 2025-2026 Unibox Contributors. Demo format follows tf-demo-parser by demostf. "
    "Projectile view deviation approach follows tf2-demo-analyser by Fidoo001. Trigger timing follows the fire logic of Unibox."
)
TickInterval = 0.015
GunWeapons = {12, 13, 14, 15, 16, 17, 18, 19, 41, 42, 43, 44, 66, 69, 71, 75, 76, 77, 85, 99, 103}
MeleeWeapons = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 64, 72, 74, 82, 96, 104, 106}
HitscanWeapons = GunWeapons | MeleeWeapons
Half, Search, MaxGap = 33, 2, 4
PitchStep, YawStep = 180 / 255, 360 / 1024
FovBuckets = [(1, 3), (3, 6), (6, 15), (15, 45), (45, 180)]
FalsePositiveRate = 0.001
MinCleanShots = 5000
TargetAccuracy = 0.99
MaxRounds, Patience, MinGain = 40, 10, 0.001
MaxTrees = 1500
TreeDepth, LearningRate = 3, 0.15
CheatsPerShot = 3
MaxCleanRows, MaxCheatRows = 240000, 600000
Flight = 200
RoundShots, EvaluationShots, SimBatch = 20000, 20000, 4000
TriggerGroup, TriggerWindow, TriggerChunk, TriggerGap = 24, 32, 250, 10
PingRange, InterpRange = (5.0, 200.0), (15.0, 100.0)
LagTicks = 24
MedianPing, PingSpread = 60.0, 0.55
SpikeChance, SpikeRange = 0.04, (40.0, 250.0)
ArrivalTicks = 6
BurstChance, BurstLength = 0.06, (2, 6)
HitHeights = (10.0, 45.0, 68.0)
HullRadius = 24.0
TraceRange = (200.0, 2000.0)
SplashHeight = 4.0
EyeHeight, BodyHeight = 68.0, 45.0
Projectiles = {
    "Rocket": (1100.0, 0.0, 23.5, (12.0, -12.0, 0.0), (-3.0, 8.0)),
    "Flare": (2000.0, 240.0, 23.5, (12.0, -12.0, 12.0), (-3.0, 8.0)),
    "Arrow": (2400.0, 160.0, 23.5, (8.0, -8.0, 8.0), (-3.0, -3.0)),
    "Bolt": (2400.0, 160.0, 23.5, (8.0, -8.0, 8.0), (-3.0, -3.0)),
    "Energy": (1100.0, 0.0, 23.5, (8.0, -8.0, 8.0), (-3.0, 8.0)),
    "Grenade": (1216.0, 800.0, 16.0, (0.0, 0.0, 0.0), (0.0, 0.0)),
    "Jar": (1020.0, 800.0, 16.0, (0.0, 0.0, 0.0), (0.0, 0.0)),
    "Cleaver": (3000.0, 800.0, 16.0, (0.0, 0.0, 0.0), (0.0, 0.0)),
    "Ball": (3000.0, 800.0, 16.0, (0.0, 0.0, 0.0), (0.0, 0.0)),
}
Kinds = tuple(Projectiles)
ProjectileClasses = {
    "CTFProjectile_Rocket": "Rocket", "CTFProjectile_Flare": "Flare", "CTFProjectile_Arrow": "Arrow",
    "CTFProjectile_HealingBolt": "Bolt", "CTFProjectile_EnergyBall": "Energy", "CTFProjectile_EnergyRing": "Energy",
    "CTFGrenadePipebombProjectile": "Grenade", "CTFProjectile_Jar": "Jar", "CTFProjectile_JarMilk": "Jar",
    "CTFProjectile_JarGas": "Jar", "CTFProjectile_Cleaver": "Cleaver", "CTFStunBall": "Ball",
    "CTFBall_Ornament": "Ball",
}
SplashKinds, SplashRadius = ("Rocket", "Grenade", "Energy"), 120.0
SplashShare, BacktrackShare = 0.3, 0.4
KindRanges = {
    "Rocket": (150, 1400), "Flare": (250, 1600), "Arrow": (300, 1800), "Bolt": (250, 1600), "Energy": (150, 1400),
    "Grenade": (200, 1100), "Jar": (100, 600), "Cleaver": (150, 900), "Ball": (200, 1200),
}
Profiles = (
    ((12, 13, 14, 15, 16, 66, 69, 71, 76, 85), 0.28, (80, 700), (0.4, 2.8), (2, 14), (10, 70)),
    ((17, 77, 99), 0.14, (500, 2200), (0.05, 0.5), (3, 20), (45, 75)),
    ((18,), 0.10, (150, 1000), (0.5, 3.0), (6, 24), (20, 65)),
    ((19, 41, 42, 44, 75, 103), 0.14, (120, 1000), (0.2, 1.6), (3, 16), (15, 70)),
    ((43,), 0.09, (150, 1100), (0.1, 1.0), (3, 16), (30, 72)),
    ((1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 64, 72, 74, 82, 96, 104, 106), 0.25, (40, 100), (0.5, 4.0), (2, 12), (15, 70)),
)
RoundScales = {"Projectile": len(Kinds)}
