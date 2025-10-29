from __future__ import annotations
from dataclasses import dataclass, field
from typing import List


@dataclass(slots=True)
class ViterbiNode:
    E0: float = 0.0
    E1: float = 0.0
    C0: float = 0.0
    C1: float = 0.0
    bp0: int = 0
    bp1: int = 1


@dataclass(slots=True)
class ViterbiWindow:
    W: int
    buf: List[ViterbiNode] = field(default_factory=list)

    def push(self, E0: float, E1: float, lam: float) -> None:
        node = ViterbiNode(E0=E0, E1=E1)
        if not self.buf:
            node.C0 = E0
            node.C1 = E1
        else:
            prev = self.buf[-1]
            C0_from0 = prev.C0 + E0
            C0_from1 = prev.C1 + lam + E0
            node.C0 = C0_from0 if C0_from0 <= C0_from1 else C0_from1
            node.bp0 = 0 if C0_from0 <= C0_from1 else 1

            C1_from1 = prev.C1 + E1
            C1_from0 = prev.C0 + lam + E1
            node.C1 = C1_from1 if C1_from1 <= C1_from0 else C1_from0
            node.bp1 = 1 if C1_from1 <= C1_from0 else 0
        self.buf.append(node)
        if len(self.buf) > self.W:
            self.buf.pop(0)

    def current_state(self) -> int:
        if not self.buf:
            return 0
        last = self.buf[-1]
        return 0 if last.C0 <= last.C1 else 1

    def margin(self) -> float:
        if not self.buf:
            return 0.0
        last = self.buf[-1]
        return abs(last.C0 - last.C1)
