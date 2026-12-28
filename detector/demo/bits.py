import struct


class Bits:
    def __init__(Self, Data, Start=0, End=None):
        Self.Data = Data
        Self.Position = Start
        Self.End = len(Data) * 8 if End is None else End

    def Read(Self, Count):
        Position = Self.Position
        Stop = Position + Count
        if Stop > Self.End:
            raise EOFError
        Self.Position = Stop
        Chunk = int.from_bytes(Self.Data[Position >> 3:(Stop + 7) >> 3], "little")
        return (Chunk >> (Position & 7)) & ((1 << Count) - 1)

    def Flag(Self):
        Position = Self.Position
        if Position >= Self.End:
            raise EOFError
        Self.Position = Position + 1
        return (Self.Data[Position >> 3] >> (Position & 7)) & 1

    def Skip(Self, Count):
        Self.Position += Count
        if Self.Position > Self.End:
            raise EOFError

    def Bytes(Self, Count):
        return Self.Read(Count * 8).to_bytes(Count, "little")

    def Sub(Self, Count):
        Inner = Bits(Self.Data, Self.Position, Self.Position + Count)
        Self.Skip(Count)
        return Inner

    def Text(Self):
        Result = bytearray()
        while True:
            Byte = Self.Read(8)
            if not Byte:
                return Result.decode("utf-8", "replace")
            Result.append(Byte)

    def Real(Self):
        return struct.unpack("<f", Self.Bytes(4))[0]

    def VarInt(Self):
        Result = 0
        for Shift in range(0, 35, 7):
            Byte = Self.Read(8)
            Result |= (Byte & 0x7F) << Shift
            if not Byte >> 7:
                break
        return Result

    def BitVar(Self):
        return Self.Read((4, 8, 12, 32)[Self.Read(2)])
