from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


def default_backward() -> None:
    pass


@dataclass(eq=False)
class Value:
    data: float
    grad: float = 0.0
    _prev: set[Value] = field(default_factory=set)
    _op: str = ""
    Backward: Callable[[], None] = field(
        default_factory=lambda: default_backward, repr=False
    )

    def back_trigger(self) -> None:
        self.grad = 1.0
        topo: list[Value] = []
        visited: set[Value] = set()

        def build(v: Value):
            if v in visited:
                return
            visited.add(v)
            for parent in v._prev:
                build(parent)
            topo.append(v)

        build(self)
        for node in reversed(topo):
            node.Backward()

    def __add__(self, other: int | Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(data=float(other))
        out = Value(self.data + other.data, _prev={self, other}, _op="+")

        def backward() -> None:
            self.grad += out.grad
            other.grad += out.grad

        out.Backward = backward
        return out

    def __mul__(self, other: int | Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(data=float(other))
        out = Value(self.data * other.data, _prev={self, other}, _op="*")

        def backward() -> None:
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out.Backward = backward
        return out


a = Value(5)
b = Value(6)
c = a * b
d = c + 7
d.back_trigger()
print(c.grad)
print(a.grad)
print(b.grad)
