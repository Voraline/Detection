import math

AllowedRate, LikelyChance, SuspiciousChance, LikelyFlags, MinSamples = 0.02, 0.001, 0.05, 3, 10


def Chance(Flagged, Total):
    return sum(math.comb(Total, Count) * AllowedRate**Count * (1 - AllowedRate) ** (Total - Count)
               for Count in range(Flagged, Total + 1))


def Verdict(Flagged, Total):
    Odds = Chance(Flagged, Total)
    if Flagged >= LikelyFlags and Odds < LikelyChance:
        return 2, "LIKELY CHEATING"
    if Flagged and Odds < SuspiciousChance:
        return 1, "SUSPICIOUS"
    if Total < MinSamples:
        return 0, "NOT ENOUGH DATA"
    return 0, "NO CLEAR EVIDENCE"


def Conclude(Results):
    print("\n" + "=" * 48)
    Worst = None
    for Name, Unit, Result in Results:
        if Result is None:
            print(f"{Name:11} not checked")
            continue
        Flagged, Total = Result
        Level, Text = Verdict(Flagged, Total)
        print(f"{Name:11} {Flagged / Total:4.0%} flagged ({Flagged}/{Total} {Unit})  {Text}")
        if Worst is None or (Level, Flagged / Total) > (Worst[0], Worst[3]):
            Worst = (Level, Text, Name, Flagged / Total)
    if Worst is None:
        print("Conclusion: NOT ENOUGH DATA")
    elif Worst[0]:
        print(f"Conclusion: {Worst[1]} - {Worst[2]}, {Worst[3]:.0%} flagged. Review the ticks before acting.")
    else:
        print(f"Conclusion: {Worst[1]}")
