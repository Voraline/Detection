def ReadCoord(Stream):
    HasInt, HasFraction = Stream.Flag(), Stream.Flag()
    if not (HasInt or HasFraction):
        return 0.0
    Sign = -1.0 if Stream.Flag() else 1.0
    Value = Stream.Read(14) + 1 if HasInt else 0
    if HasFraction:
        Value += Stream.Read(5) / 32
    return Sign * Value


def ReadCoordMp(Stream, Integral, Low):
    InBounds, HasInt = Stream.Flag(), Stream.Flag()
    Width = 11 if InBounds else 14
    if Integral:
        if not HasInt:
            return 0.0
        Negative = Stream.Flag()
        Value = Stream.Read(Width) + 1
    else:
        Negative = Stream.Flag()
        Value = Stream.Read(Width) + 1 if HasInt else 0
        Fraction = 3 if Low else 5
        Value += Stream.Read(Fraction) / (1 << Fraction)
    return float(-Value if Negative else Value)
