import struct

from detector.demo.bits import Bits
from detector.demo.player import NewPlayer
from detector.demo.snappy import Snappy


class StringTableReader:
    def Snapshots(Self, Stream):
        for _ in range(Stream.Read(8)):
            Name = Stream.Text()
            for Index in range(Stream.Read(16)):
                Text = Stream.Text()
                Extra = Stream.Bytes(Stream.Read(16)) if Stream.Flag() else None
                Self.Entry(Name, Index, Text, Extra)
            if Stream.Flag():
                for _ in range(Stream.Read(16)):
                    Stream.Text()
                    if Stream.Flag():
                        Stream.Bytes(Stream.Read(16))

    def Entry(Self, Name, Index, Text, Extra):
        if Name == "userinfo":
            Self.User(Index, Text, Extra)
        elif Name == "instancebaseline" and isinstance(Extra, bytes) and Text and Text.isdigit():
            Self.Static[int(Text)] = Extra

    def User(Self, Index, Text, Extra):
        if not isinstance(Extra, bytes) or len(Extra) < 68:
            return
        Steam = Extra[36:68].split(b"\0")[0].decode("ascii", "replace")
        if not Steam:
            return
        if Text is not None:
            if not Text.isdigit():
                return
            Index = int(Text)
        Account = Steam.rstrip("]").rsplit(":", 1)[-1]
        Identity = str(int(Account) + 76561197960265728) if Account.isdigit() else "0"
        Player = Self.Players.setdefault(Index + 1, NewPlayer())
        Player["Info"] = (struct.unpack_from("<I", Extra, 32)[0], Identity)

    def CreateTable(Self, Stream):
        Name = Stream.Text()
        Maximum = Stream.Read(16)
        Count = Stream.Read(Maximum.bit_length())
        Length = Stream.VarInt() if Self.Protocol > 23 else Stream.Read(20)
        Fixed = None
        if Stream.Flag():
            Stream.Skip(12)
            Fixed = Stream.Read(4)
        Compressed = Stream.Flag()
        Payload = Stream.Sub(Length)
        Table = (Name, Maximum, Fixed)
        Self.StringTables.append(Table)
        if Name not in ("userinfo", "instancebaseline"):
            return
        if Compressed:
            Payload.Skip(32)
            Size = Payload.Read(32)
            if Payload.Bytes(4) != b"SNAP":
                raise KeyError("Compression")
            Payload = Bits(Snappy(Payload.Bytes(Size - 4)))
        Self.TableEntries(Payload, Table, Count)

    def UpdateTable(Self, Stream):
        Index = Stream.Read(5)
        Count = Stream.Read(16) if Stream.Flag() else 1
        Payload = Stream.Sub(Stream.Read(20))
        Table = Self.StringTables[Index]
        if Table[0] in ("userinfo", "instancebaseline"):
            Self.TableEntries(Payload, Table, Count)

    def TableEntries(Self, Stream, Table, Count):
        Name, Maximum, Fixed = Table
        Last, History = -1, []
        for _ in range(Count):
            Index = Last + 1 if Stream.Flag() else Stream.Read(Maximum.bit_length() - 1)
            Last = Index
            Text, Extra = None, None
            if Stream.Flag():
                if Stream.Flag():
                    Source, Copy = Stream.Read(5), Stream.Read(5)
                    Rest = Stream.Text()
                    Previous = History[-32:]
                    Old = Previous[Source] if Source < len(Previous) else None
                    Text = Old[:Copy] + Rest if Old is not None else Rest
                else:
                    Text = Stream.Text()
            if Stream.Flag():
                Extra = Stream.Read(Fixed) if Fixed is not None else Stream.Bytes(Stream.Read(14))
            History.append(Text)
            Self.Entry(Name, Index, Text, Extra)
