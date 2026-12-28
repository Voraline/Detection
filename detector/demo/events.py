class EventReader:
    def EventList(Self, Stream):
        Count = Stream.Read(9)
        Payload = Stream.Sub(Stream.Read(20))
        for _ in range(Count):
            Identifier, Name = Payload.Read(9), Payload.Text()
            Entries = []
            while True:
                Kind = Payload.Read(3)
                if not Kind:
                    break
                Entries.append((Kind, Payload.Text()))
            Self.Events[Identifier] = (Name, Entries)

    def Event(Self, Stream):
        Identifier = Stream.Read(9)
        if not Self.Events:
            return
        Name, Entries = Self.Events[Identifier]
        if Name != "player_hurt":
            return
        Readers = {1: Stream.Text, 2: Stream.Real, 3: lambda: Stream.Read(32), 4: lambda: Stream.Read(16),
                   5: lambda: Stream.Read(8), 6: Stream.Flag, 7: lambda: None}
        Values = {Key: Readers[Kind]() for Kind, Key in Entries}
        Self.Pending.append((Values["attacker"], Values["userid"], Values["weaponid"]))
