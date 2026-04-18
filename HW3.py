# -*- coding: utf-8 -*-
"""
Created on Fri Apr 17 22:30:16 2026

@author: vamsi emani
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Tuple

# ------------------------------------------------------------
# Optional Graph Rendering
# ------------------------------------------------------------
try:
    from graphviz import Digraph
    HAS_GRAPH = True
except Exception:
    HAS_GRAPH = False


# ------------------------------------------------------------
# Expression Node Definition
# ------------------------------------------------------------
@dataclass(frozen=True)
class Node:
    kind: str
    a: "Node | None" = None
    b: "Node | None" = None
    label: str | None = None
    prob: Fraction | None = None

    # ----- evaluation -----
    def eval(self) -> Fraction:
        if self.kind == "SRC":
            return self.prob
        if self.kind == "ZERO":
            return Fraction(0, 1)
        if self.kind == "ONE":
            return Fraction(1, 1)
        if self.kind == "INV":
            return Fraction(1, 1) - self.a.eval()
        if self.kind == "MUL":
            return self.a.eval() * self.b.eval()
        raise RuntimeError("Invalid node type")

    # ----- size metric -----
    def count(self) -> int:
        if self.kind in {"SRC", "ZERO", "ONE"}:
            return 1
        if self.kind == "INV":
            return 1 + self.a.count()
        if self.kind == "MUL":
            return 1 + self.a.count() + self.b.count()
        raise RuntimeError("Invalid node type")

    # ----- string form -----
    def dump(self) -> str:
        if self.kind == "SRC":
            return self.label
        if self.kind == "ZERO":
            return "0"
        if self.kind == "ONE":
            return "1"
        if self.kind == "INV":
            return f"NOT({self.a.dump()})"
        if self.kind == "MUL":
            return f"AND({self.a.dump()}, {self.b.dump()})"
        raise RuntimeError("Invalid node type")

    # ----- canonical representation -----
    def canon(self) -> str:
        if self.kind == "SRC":
            return self.label
        if self.kind == "ZERO":
            return "0"
        if self.kind == "ONE":
            return "1"
        if self.kind == "INV":
            return f"N({self.a.canon()})"
        if self.kind == "MUL":
            x, y = self.a.canon(), self.b.canon()
            return f"A({min(x,y)},{max(x,y)})"
        raise RuntimeError("Invalid node type")


# ------------------------------------------------------------
# Constructors
# ------------------------------------------------------------
def source(name: str, p: Fraction) -> Node:
    return Node("SRC", label=name, prob=p)

def zero() -> Node:
    return Node("ZERO")

def one() -> Node:
    return Node("ONE")

def inv(x: Node) -> Node:
    return Node("INV", a=x)

def mul(x: Node, y: Node) -> Node:
    if x.canon() <= y.canon():
        return Node("MUL", a=x, b=y)
    return Node("MUL", a=y, b=x)


# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------
def str_to_frac(s: str) -> Fraction:
    return Fraction(Decimal(s))

def metric(n: Node, tgt: Fraction) -> Tuple[Fraction, int, int]:
    return (abs(n.eval() - tgt), n.count(), len(n.dump()))

def prune_best(nodes: List[Node]) -> Dict[Fraction, Node]:
    best: Dict[Fraction, Node] = {}
    for n in nodes:
        val = n.eval()
        if val not in best or (
            n.count(), len(n.dump())
        ) < (best[val].count(), len(best[val].dump())):
            best[val] = n
    return best


# ------------------------------------------------------------
# Beam Search (Q2a)
# ------------------------------------------------------------
def beam_search(target: str, depth=7, width=250, cap=180) -> Node:
    tgt = str_to_frac(target)

    A = source("A", Fraction(2, 5))
    B = source("B", Fraction(1, 2))

    base = [A, B, inv(A), inv(B)]
    memory = prune_best(base)
    frontier = list(memory.values())

    best = min(frontier, key=lambda n: metric(n, tgt))

    for _ in range(depth):
        frontier = sorted(frontier, key=lambda n: metric(n, tgt))[:width]
        subset = frontier[:cap]

        expanded = []

        for n in subset:
            expanded.append(inv(n))

        for i in range(len(subset)):
            for j in range(i, len(subset)):
                expanded.append(mul(subset[i], subset[j]))

        combined = list(memory.values()) + expanded
        memory = prune_best(combined)

        frontier = sorted(memory.values(), key=lambda n: metric(n, tgt))[:width]

        candidate = frontier[0]
        if metric(candidate, tgt) < metric(best, tgt):
            best = candidate

        if candidate.eval() == tgt:
            return candidate

    return best


# ------------------------------------------------------------
# Binary Construction (Q2b)
# ------------------------------------------------------------
def binary_builder(bits: str) -> Node:
    H = source("H", Fraction(1, 2))
    result = zero()

    for bit in reversed(bits):
        if bit == "0":
            result = mul(H, result)
        elif bit == "1":
            result = inv(mul(H, inv(result)))
        else:
            raise ValueError("Invalid bit string")

    return result


# ------------------------------------------------------------
# Visualization
# ------------------------------------------------------------
def draw_tree(root: Node, filename: str):
    if not HAS_GRAPH:
        print("[warn] graphviz unavailable")
        return

    g = Digraph(format="png")
    g.attr(rankdir="LR")

    counter = 0

    def visit(n: Node):
        nonlocal counter
        counter += 1
        my_id = f"id{counter}"

        if n.kind == "SRC":
            g.node(my_id, f"{n.label}\nP={float(n.eval()):.6f}")
            return my_id

        if n.kind in {"ZERO", "ONE"}:
            g.node(my_id, f"{n.dump()}")
            return my_id

        if n.kind == "INV":
            g.node(my_id, f"NOT\n{float(n.eval()):.6f}")
            child = visit(n.a)
            g.edge(child, my_id)
            return my_id

        if n.kind == "MUL":
            g.node(my_id, f"AND\n{float(n.eval()):.6f}")
            l = visit(n.a)
            r = visit(n.b)
            g.edge(l, my_id)
            g.edge(r, my_id)
            return my_id

    root_id = visit(root)
    g.node("OUT", f"OUT\n{float(root.eval()):.6f}")
    g.edge(root_id, "OUT")

    g.render(filename, cleanup=True)


# ------------------------------------------------------------
# Reporting
# ------------------------------------------------------------
def report(title: str, expr: Node, tgt: Fraction | None = None):
    print("=" * 70)
    print(title)
    print(expr.dump())
    print("Value:", expr.eval(), float(expr.eval()))
    print("Size:", expr.count())

    if tgt:
        err = abs(expr.eval() - tgt)
        print("Target:", tgt, float(tgt))
        print("Error:", err, float(err))


# ------------------------------------------------------------
# Main Driver
# ------------------------------------------------------------
def main():
    out = Path("q2_outputs")
    out.mkdir(exist_ok=True)

    print("\n--- Q2(a) ---\n")

    targets = ["0.8881188", "0.2119209", "0.5555555"]

    for i, t in enumerate(targets, 1):
        res = beam_search(t)
        tgt = str_to_frac(t)

        report(f"Case {i}: {t}", res, tgt)
        draw_tree(res, str(out / f"a_{i}"))

    print("\n--- Q2(b) ---\n")

    patterns = ["1011111", "1101111", "1010111"]

    for i, b in enumerate(patterns, 1):
        res = binary_builder(b)

        tgt = Fraction(0, 1)
        for idx, bit in enumerate(b, 1):
            if bit == "1":
                tgt += Fraction(1, 2**idx)

        report(f"Binary {b}", res, tgt)
        draw_tree(res, str(out / f"b_{i}"))

    print("Outputs stored in:", out.resolve())


if __name__ == "__main__":
    main()