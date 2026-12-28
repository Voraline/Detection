from detector.config import ProjectileClasses
from detector.demo.bits import Bits
from detector.demo.player import NewPlayer


class EntityReader:
    def Entities(Self, Stream):
        Stream.Skip(11)
        Delta = Stream.Flag()
        if Delta:
            Stream.Skip(32)
        Base = Stream.Flag()
        Updated = Stream.Read(11)
        Length = Stream.Read(20)
        Refresh = Stream.Flag()
        Entered = []
        Payload = Stream.Sub(Length)
        Index = -1
        for _ in range(Updated):
            Index += Payload.BitVar() + 1
            Update = Payload.Read(2)
            Values = {}
            if Update == 2:
                Self.EntityClasses[Index] = Payload.Read(len(Self.Classes).bit_length())
                Payload.Skip(10)
            if Update in (0, 2):
                Values = Self.ReadProps(Payload, Self.EntityClasses[Index])
            if Index not in Self.EntityClasses:
                continue
            Class = Self.EntityClasses[Index]
            Name = Self.Classes[Class][0]
            if Update == 2:
                Entered.append((Index, Class, Values))
            if Name == "CTFPlayer" or Name in ProjectileClasses:
                if Update == 2:
                    Values = {**Self.Baseline(Base, Index, Class, Delta), **Values}
                Self.Apply(Index, Name, Update, Values)
        if Refresh:
            Self.Instance[1 - Base] = dict(Self.Instance[Base])
            for Index, Class, Values in Entered:
                Old = Self.Instance[Base].get(Index)
                if Old and Old[0] == Class and Delta:
                    Values = {**Old[1], **Values}
                Self.Instance[1 - Base][Index] = (Class, Values)
        if Delta:
            while Payload.Flag():
                Self.Projectiles.pop(Payload.Read(11), None)

    def ReadProps(Self, Stream, Class):
        Sender, Values, Prop = Self.Senders[Class], {}, -1
        while Stream.Flag():
            Prop += Stream.BitVar() + 1
            Key, Reader = Sender[Prop]
            Values[Key] = Reader(Stream)
        return Values

    def Baseline(Self, Base, Index, Class, Delta):
        Old = Self.Instance[Base].get(Index)
        if Old and Old[0] == Class and Delta:
            return Old[1]
        if Class not in Self.Static:
            return {}
        return Self.ReadProps(Bits(Self.Static[Class]), Class)

    def Apply(Self, Index, ClassName, Update, Values):
        if ClassName == "CTFPlayer":
            Player = Self.Players.setdefault(Index, NewPlayer())
            Player["Visible"] = Update in (0, 2)
            for (Table, Name), Value in Values.items():
                if Table in ("DT_TFLocalPlayerExclusive", "DT_TFNonLocalPlayerExclusive"):
                    if Name == "m_vecOrigin":
                        Player["X"], Player["Y"] = Value[0], Value[1]
                    elif Name == "m_vecOrigin[2]":
                        Player["Z"] = Value
                    elif Name == "m_angEyeAngles[0]":
                        Player["Pitch"] = Value
                    elif Name == "m_angEyeAngles[1]":
                        Player["Yaw"] = Value
                elif Table == "DT_BasePlayer" and Name == "m_lifeState":
                    Player["Alive"] = Value == 0
        elif ClassName in ProjectileClasses:
            if Update == 3:
                Self.Projectiles.pop(Index, None)
                return
            Shot = Self.Projectiles.setdefault(
                Index, {"Kind": ProjectileClasses[ClassName], "Position": (0, 0, 0), "Rotation": (0, 0, 0),
                        "Velocity": (0, 0, 0)})
            for (_, Name), Value in Values.items():
                if Name == "m_vecOrigin":
                    Shot["Position"] = Value
                elif Name == "m_angRotation":
                    Shot["Rotation"] = Value
                elif Name == "m_vInitialVelocity" and any(Value):
                    Shot["Velocity"] = Value
