import struct
import collections
import numpy as np

from detector.aim.angles import LaunchAngle
from detector.config import HitscanWeapons
from detector.demo.bits import Bits
from detector.demo.entities import EntityReader
from detector.demo.events import EventReader
from detector.demo.messages import MessageReader
from detector.demo.stringtables import StringTableReader
from detector.demo.tables import Flatten, ReadTables


class Demo(MessageReader, StringTableReader, EventReader, EntityReader):
    def __init__(Self, Path):
        with open(Path, "rb") as File:
            Self.Data = File.read()
        if Self.Data[:8] != b"HL2DEMO\0":
            raise ValueError(f"{Path} is not a Source demo")
        Self.Protocol = struct.unpack_from("<i", Self.Data, 12)[0]
        Self.Classes, Self.Senders, Self.EntityClasses = [], [], {}
        Self.StringTables, Self.Events = [], {}
        Self.Static, Self.Instance = {}, [{}, {}]
        Self.Players, Self.Projectiles, Self.Live = {}, {}, set()
        Self.Tracks = collections.defaultdict(dict)
        Self.Hits, Self.Launches, Self.Pending = set(), [], []
        Self.Tick, Self.Offset = 0, 0
        try:
            Self.Parse()
        except (EOFError, KeyError, IndexError, struct.error) as Error:
            Reason = str(Error) or f"could not read data ({type(Error).__name__})"
            print(f"{Path}: stopped at tick {Self.Tick}, {Self.Offset / len(Self.Data):.1%} into the file: "
                  f"{Reason}. Everything before this was used.")

    def Parse(Self):
        Data, Position = Self.Data, 1072
        while Position < len(Data):
            Kind = Data[Position]
            if Kind == 7:
                break
            Tick = struct.unpack_from("<I", Data, Position + 1)[0]
            Position += 5
            Self.Tick, Self.Offset = Tick, Position
            if Kind == 3:
                continue
            Position += {1: 84, 2: 84, 5: 4}.get(Kind, 0)
            Length = struct.unpack_from("<I", Data, Position)[0]
            Position += 4
            if Position + Length > len(Data):
                raise EOFError("the file is cut off mid-record")
            if Kind in (1, 2):
                Self.Messages(Bits(Data[Position:Position + Length]))
                if Kind == 2:
                    Self.Snapshot(Tick)
            elif Kind == 6:
                Tables, Self.Classes = ReadTables(Bits(Data[Position:Position + Length]))
                Self.Senders = [Flatten(Tables, Table) for _, Table in Self.Classes]
            elif Kind == 8:
                Self.Snapshots(Bits(Data[Position:Position + Length]))
            Position += Length

    def Snapshot(Self, Tick):
        for Attacker, Victim, Weapon in Self.Pending:
            if Weapon in HitscanWeapons and Attacker != Victim:
                Self.Hits.add((Tick, Attacker, Victim, Weapon))
        Self.Pending = []
        for Index, Shot in Self.Projectiles.items():
            if Index not in Self.Live and Shot["Kind"]:
                Self.Launches.append((Tick, Shot["Kind"], np.array(Shot["Position"], float),
                                      LaunchAngle(Shot["Velocity"], Shot["Rotation"]),
                                      float(np.linalg.norm(Shot["Velocity"]))))
        Self.Live = set(Self.Projectiles)
        for Player in Self.Players.values():
            if Player["Info"]:
                User, Identity = Player["Info"]
                Self.Tracks[(User, Identity)][Tick] = (
                    np.array((Player["Pitch"], Player["Yaw"])),
                    np.array((Player["X"], Player["Y"], Player["Z"])),
                    Player["Alive"] and Player["Visible"])
