from detector.demo.coords import ReadCoord


class MessageReader:
    def Messages(Self, Stream):
        while Stream.End - Stream.Position > 6:
            Kind = Stream.Read(6)
            if Kind == 0:
                continue
            elif Kind == 2:
                Stream.Skip(32), Stream.Text(), Stream.Skip(1)
            elif Kind == 3:
                Stream.Skip(64)
            elif Kind in (4, 7):
                Stream.Text()
            elif Kind == 5:
                for _ in range(Stream.Read(8) * 2):
                    Stream.Text()
            elif Kind == 6:
                Stream.Skip(40)
            elif Kind == 8:
                Stream.Skip(16 + 32 + 2 + 32 + 16 + 128 + 8 + 8 + 32 + 8)
                for _ in range(4):
                    Stream.Text()
                Stream.Skip(1)
            elif Kind == 10:
                Count = Stream.Read(16)
                if not Stream.Flag():
                    for _ in range(Count):
                        Stream.Skip(Count.bit_length()), Stream.Text(), Stream.Text()
            elif Kind == 11:
                Stream.Skip(1)
            elif Kind == 12:
                Self.CreateTable(Stream)
            elif Kind == 13:
                Self.UpdateTable(Stream)
            elif Kind == 14:
                Stream.Text()
                if Stream.Read(8) == 255:
                    Stream.Skip(16)
            elif Kind == 15:
                Stream.Skip(16)
                Stream.Skip(Stream.Read(16))
            elif Kind == 17:
                Reliable = Stream.Flag()
                if not Reliable:
                    Stream.Skip(8)
                Stream.Skip(Stream.Read(8 if Reliable else 16))
            elif Kind == 18:
                Stream.Skip(11)
            elif Kind == 19:
                Stream.Skip(49)
            elif Kind == 21:
                Present = [Stream.Flag() for _ in range(3)]
                for Has in Present:
                    if Has:
                        ReadCoord(Stream)
                Stream.Skip(9)
                if Stream.Flag():
                    Stream.Skip(11 + (13 if Self.Protocol > 23 else 12))
                Stream.Skip(1)
            elif Kind == 23:
                Stream.Skip(8)
                Stream.Skip(Stream.Read(11))
            elif Kind == 24:
                Stream.Skip(20)
                Stream.Skip(Stream.Read(11))
            elif Kind == 25:
                Self.Event(Stream.Sub(Stream.Read(11)))
            elif Kind == 26:
                Self.Entities(Stream)
            elif Kind == 27:
                Stream.Skip(8)
                Stream.Skip(Stream.VarInt() if Self.Protocol > 23 else Stream.Read(17))
            elif Kind == 28:
                Stream.Skip(14 if Self.Protocol > 22 else 13)
            elif Kind == 29:
                Stream.Skip(16)
                Stream.Skip(Stream.Read(16) * 8)
            elif Kind == 30:
                Self.EventList(Stream)
            elif Kind == 31:
                Stream.Skip(32), Stream.Text()
            elif Kind == 32:
                Stream.Skip(Stream.Read(32) * 8)
            else:
                raise KeyError(Kind)
