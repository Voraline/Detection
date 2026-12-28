from detector.demo.constants import (
    ArrayType, ChangesOften, Collapsible, Exclude, FloatType, InsideArray, NoScale, TableType,
)
from detector.demo.props import PropReader


def ReadTables(Stream):
    Tables = {}
    while Stream.Flag():
        Stream.Flag()
        TableName = Stream.Text()
        Props, Element = [], None
        for _ in range(Stream.Read(10)):
            Prop = {"Kind": Stream.Read(5), "Name": Stream.Text(), "Flags": Stream.Read(16), "Table": TableName}
            if Prop["Flags"] & Exclude or Prop["Kind"] == TableType:
                Prop["Target"] = Stream.Text()
            elif Prop["Kind"] == ArrayType:
                Prop["Elements"] = Stream.Read(10)
            else:
                Prop["Low"], Prop["High"], Prop["Count"] = Stream.Real(), Stream.Real(), Stream.Read(7)
                if Prop["Flags"] & NoScale and Prop["Kind"] == FloatType:
                    Prop["Count"] = 32
            if Prop["Flags"] & InsideArray:
                Element = Prop
                continue
            if Element is not None:
                Prop["Inner"], Element = Element, None
            Props.append(Prop)
        Tables[TableName] = Props
    Classes = []
    for _ in range(Stream.Read(16)):
        Stream.Read(16)
        Classes.append((Stream.Text(), Stream.Text()))
    return Tables, Classes


def Flatten(Tables, Root):
    Excluded, Visited = set(), set()

    def FindExcludes(Name):
        Visited.add(Name)
        for Prop in Tables[Name]:
            if Prop["Flags"] & Exclude:
                Excluded.add((Prop["Target"], Prop["Name"]))
            elif Prop["Kind"] == TableType and Prop["Target"] not in Visited:
                FindExcludes(Prop["Target"])

    Flat, Stack = [], []

    def Collapse(Name, Local):
        Stack.append(Name)
        for Prop in Tables[Name]:
            if Prop["Flags"] & Exclude or (Prop["Table"], Prop["Name"]) in Excluded:
                continue
            if Prop["Kind"] != TableType:
                Local.append(Prop)
            elif Prop["Target"] not in Stack:
                if Prop["Flags"] & Collapsible:
                    Collapse(Prop["Target"], Local)
                else:
                    Append(Prop["Target"])
        Stack.pop()

    def Append(Name):
        Local = []
        Collapse(Name, Local)
        Flat.extend(Local)

    FindExcludes(Root)
    Append(Root)
    Start = 0
    for Index in range(len(Flat)):
        if Flat[Index]["Flags"] & ChangesOften:
            Flat[Index], Flat[Start] = Flat[Start], Flat[Index]
            Start += 1
    return [((Prop["Table"], Prop["Name"]), PropReader(Prop)) for Prop in Flat]
