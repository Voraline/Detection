def Snappy(Data):
    Position, Shift = 0, 0
    while Data[Position] & 0x80:
        Position += 1
    Position += 1
    Output = bytearray()
    while Position < len(Data):
        Tag = Data[Position]
        Position += 1
        Kind = Tag & 3
        if Kind == 0:
            Length = Tag >> 2
            if Length >= 60:
                Extra = Length - 59
                Length = int.from_bytes(Data[Position:Position + Extra], "little")
                Position += Extra
            Length += 1
            Output += Data[Position:Position + Length]
            Position += Length
            continue
        if Kind == 1:
            Length = 4 + ((Tag >> 2) & 7)
            Offset = ((Tag >> 5) << 8) | Data[Position]
            Position += 1
        else:
            Width = 2 if Kind == 2 else 4
            Length = 1 + (Tag >> 2)
            Offset = int.from_bytes(Data[Position:Position + Width], "little")
            Position += Width
        for _ in range(Length):
            Output.append(Output[-Offset])
    return bytes(Output)
