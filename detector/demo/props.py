from detector.demo.bits import Bits
from detector.demo.constants import (
    ArrayType, Coord, CoordMp, CoordMpIntegral, CoordMpLow, FloatType, IntType, NoScale,
    NormalVarInt, StringType, Unsigned, VectorType,
)
from detector.demo.coords import ReadCoord, ReadCoordMp


def FloatReader(Flags, Count, Low, High):
    if Flags & Coord:
        return ReadCoord
    if Flags & CoordMp:
        return lambda Stream: ReadCoordMp(Stream, False, False)
    if Flags & CoordMpLow:
        return lambda Stream: ReadCoordMp(Stream, False, True)
    if Flags & CoordMpIntegral:
        return lambda Stream: ReadCoordMp(Stream, True, False)
    if Flags & NoScale:
        return Bits.Real
    if Flags & NormalVarInt:
        def Normal(Stream):
            Negative = Stream.Flag()
            Value = Stream.Read(11) / 2047
            return -Value if Negative else Value
        return Normal
    Scale = (High - Low) / ((1 << Count) - 1) if Count else 0.0
    return lambda Stream: Low + Stream.Read(Count) * Scale


def PropReader(Prop):
    Kind, Flags, Count = Prop["Kind"], Prop["Flags"], Prop.get("Count", 32)
    if Kind == IntType:
        if Flags & NormalVarInt:
            if Flags & Unsigned:
                return Bits.VarInt

            def Zigzag(Stream):
                Value = Stream.VarInt()
                return (Value >> 1) ^ -(Value & 1)
            return Zigzag
        if Flags & Unsigned:
            return lambda Stream: Stream.Read(Count)

        def Signed(Stream):
            Value = Stream.Read(Count)
            return Value - (1 << Count) if Count and Value >> (Count - 1) else Value
        return Signed
    if Kind == StringType:
        return lambda Stream: Stream.Bytes(Stream.Read(9))
    if Kind == ArrayType:
        Width = Prop["Elements"].bit_length()
        Inner = PropReader(Prop["Inner"])
        return lambda Stream: [Inner(Stream) for _ in range(Stream.Read(Width))]
    Single = FloatReader(Flags, Count, Prop.get("Low", 0.0), Prop.get("High", 0.0))
    if Kind == FloatType:
        return Single
    if Kind == VectorType:
        return lambda Stream: (Single(Stream), Single(Stream), Single(Stream))
    return lambda Stream: (Single(Stream), Single(Stream))
