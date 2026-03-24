#!/usr/bin/env python3
import math
import random
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt


# ============================================================
# Gillespie SSA utilities
# ============================================================

@dataclass(frozen=True)
class Reaction:
    name: str
    reactants: Dict[str, int]
    products: Dict[str, int]
    k: float


def comb2(n: int) -> float:
    return 0.5 * n * (n - 1)


def propensity(st: Dict[str, int], r: Reaction) -> float:
    """Mass-action propensity; stoich 1 or 2 only."""
    a = r.k
    for sp, nu in r.reactants.items():
        x = st.get(sp, 0)
        if x < nu:
            return 0.0
        if nu == 1:
            a *= x
        elif nu == 2:
            a *= comb2(x)
        else:
            raise ValueError("Expected stoichiometry 1 or 2 only.")
    return a


def fire(st: Dict[str, int], r: Reaction) -> None:
    for sp, nu in r.reactants.items():
        st[sp] = st.get(sp, 0) - nu
    for sp, nu in r.products.items():
        st[sp] = st.get(sp, 0) + nu


def ssa_until_quiescent(
    reactions: List[Reaction],
    init: Dict[str, int],
    rng: random.Random,
    max_events: int = 20_000_000,
) -> Dict[str, int]:
    """Run SSA until no reaction can fire (a0=0)."""
    st = dict(init)
    for _ in range(max_events):
        props = [propensity(st, r) for r in reactions]
        a0 = sum(props)
        if a0 <= 0.0:
            return st
        pick = rng.random() * a0
        cum = 0.0
        for r, ai in zip(reactions, props):
            cum += ai
            if pick <= cum:
                fire(st, r)
                break
    raise RuntimeError("Exceeded max_events before quiescence.")


# ============================================================
# /8 module using three halving stages (2 -> 1, repeated)
# gated by a phase indicator (b/g/r).
# Includes small decays so the phase can quiesce.
# ============================================================

def div8_gated(src: str, out: str, gate: str, tag: str, k_fast: float, k_cleanup: float) -> List[Reaction]:
    s2 = f"{tag}_2"
    s4 = f"{tag}_4"
    return [
        Reaction(f"{tag}_h1", {src: 2, gate: 1}, {s2: 1, gate: 1}, k_fast),
        Reaction(f"{tag}_h2", {s2: 2, gate: 1}, {s4: 1, gate: 1}, k_fast),
        Reaction(f"{tag}_h3", {s4: 2, gate: 1}, {out: 1, gate: 1}, k_fast),

        # cleanup of leftovers so we can reach quiescence
        Reaction(f"{tag}_decay_{src}", {src: 1}, {}, k_cleanup),
        Reaction(f"{tag}_decay_{s2}", {s2: 1}, {}, k_cleanup),
        Reaction(f"{tag}_decay_{s4}", {s4: 1}, {}, k_cleanup),
    ]


# ============================================================
# 3-phase RGB biquad (keeps same working math)
#
# We compute:
#   W = X + (1/8)B1 + (1/8)B2
#   Y = (1/8)W + (1/8)B1 + (1/8)B2
#   B1 <- W
#   B2 <- old B1
#
# Naming:
#   A = W
#   C = (1/8)B1 contribution to Y
#   E = (1/8)B2 contribution to Y
#
# Phases:
#   b: fanout / split delays
#   g: compute A and next delays
#   r: compute Y and commit delays
# ============================================================

def make_blue_phase(k_slow: float, k_cleanup: float) -> List[Reaction]:
    """
    BLUE phase (b=1):
      Split B1 and B2 into copies for feedback and output, and keep old B1 for shifting.
      This consumes B1,B2 and creates:
        B1_old, B1_fb, B1_y
        B2_fb, B2_y
    """
    rxns: List[Reaction] = []
    rxns.append(Reaction("split_B1",
                         {"B1": 1, "b": 1},
                         {"B1_old": 1, "B1_fb": 1, "B1_y": 1, "b": 1},
                         k_slow))
    rxns.append(Reaction("split_B2",
                         {"B2": 1, "b": 1},
                         {"B2_fb": 1, "B2_y": 1, "b": 1},
                         k_slow))
    # cleanup any stragglers (rare)
    for sp in ["B1", "B2"]:
        rxns.append(Reaction(f"decay_{sp}", {sp: 1}, {}, k_cleanup))
    return rxns


def make_green_phase(k_slow: float, k_fast: float, k_cleanup: float) -> List[Reaction]:
    """
    GREEN phase (g=1):
      A = X + (B1_fb/8) + (B2_fb/8)
      B2_new = B1_old
      split A into B1_new + A_y (A_y used for Y in red phase)
    """
    rxns: List[Reaction] = []

    rxns.append(Reaction("X_to_A", {"X": 1, "g": 1}, {"A": 1, "g": 1}, k_fast))

    rxns += div8_gated("B1_fb", "A", "g", "b1fb", k_fast, k_cleanup)
    rxns += div8_gated("B2_fb", "A", "g", "b2fb", k_fast, k_cleanup)

    rxns.append(Reaction("B1old_to_B2new", {"B1_old": 1, "g": 1}, {"B2_new": 1, "g": 1}, k_fast))
    rxns.append(Reaction("split_A", {"A": 1, "g": 1}, {"B1_new": 1, "A_y": 1, "g": 1}, k_slow))

    # cleanup any leftover A or B1_old
    for sp in ["A", "B1_old"]:
        rxns.append(Reaction(f"decay_{sp}", {sp: 1}, {}, k_cleanup))

    return rxns


def make_red_phase(k_fast: float, k_cleanup: float) -> List[Reaction]:
    """
    RED phase (r=1):
      Y = (A_y/8) + (B1_y/8) + (B2_y/8)
      commit: B1 <- B1_new, B2 <- B2_new
    """
    rxns: List[Reaction] = []

    # (A_y)/8 -> Y
    rxns += div8_gated("A_y", "Y", "r", "ay", k_fast, k_cleanup)

    # (B1_y)/8 -> C, then C -> Y
    rxns += div8_gated("B1_y", "C", "r", "b1y", k_fast, k_cleanup)
    rxns.append(Reaction("C_to_Y", {"C": 1, "r": 1}, {"Y": 1, "r": 1}, k_fast))

    # (B2_y)/8 -> E, then E -> Y
    rxns += div8_gated("B2_y", "E", "r", "b2y", k_fast, k_cleanup)
    rxns.append(Reaction("E_to_Y", {"E": 1, "r": 1}, {"Y": 1, "r": 1}, k_fast))

    # commit delays
    rxns.append(Reaction("commit_B1", {"B1_new": 1, "r": 1}, {"B1": 1, "r": 1}, k_fast))
    rxns.append(Reaction("commit_B2", {"B2_new": 1, "r": 1}, {"B2": 1, "r": 1}, k_fast))

    # cleanup leftovers
    for sp in ["A_y", "B1_y", "B2_y", "B1_new", "B2_new", "C", "E"]:
        rxns.append(Reaction(f"decay_{sp}", {sp: 1}, {}, k_cleanup))

    return rxns


def run_one_cycle(mem: Dict[str, int], Xval: int, rng: random.Random,
                  k_slow: float, k_fast: float, k_cleanup: float) -> Tuple[Dict[str, int], int]:
    blue = make_blue_phase(k_slow, k_cleanup)
    green = make_green_phase(k_slow, k_fast, k_cleanup)
    red = make_red_phase(k_fast, k_cleanup)

    # Start cycle: load X, clear Y, set BLUE go-indicator
    st0 = {
        "X": Xval,
        "Y": 0,
        "B1": mem.get("B1", 0),
        "B2": mem.get("B2", 0),
        "b": 1, "g": 0, "r": 0
    }

    stB = ssa_until_quiescent(blue, st0, rng=rng)

    # Switch to GREEN externally (keep solution as-is)
    stB["b"] = 0
    stB["g"] = 1
    stG = ssa_until_quiescent(green, stB, rng=rng)

    # Switch to RED externally (keep solution as-is)
    stG["g"] = 0
    stG["r"] = 1
    stR = ssa_until_quiescent(red, stG, rng=rng)

    Yout = stR.get("Y", 0)
    next_mem = {"B1": stR.get("B1", 0), "B2": stR.get("B2", 0)}
    return next_mem, Yout


# ============================================================
# Main: 5 cycles + plot (same axis, label every Y point)
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--k_slow", type=float, default=2.0)
    ap.add_argument("--k_fast", type=float, default=2000.0)
    ap.add_argument("--k_cleanup", type=float, default=0.05)
    args = ap.parse_args()

    X_inputs = [100, 5, 500, 20, 250]
    rng = random.Random(args.seed)

    allY: List[List[int]] = []
    for _ in range(args.runs):
        mem = {"B1": 0, "B2": 0}
        Ys: List[int] = []
        for x in X_inputs:
            mem, y = run_one_cycle(mem, x, rng, args.k_slow, args.k_fast, args.k_cleanup)
            Ys.append(y)
        allY.append(Ys)

    print("Inputs X:", X_inputs)
    print("Outputs Y (run 1):", allY[0])

    # Output series for plotting
    if args.runs == 1:
        Y_plot = allY[0]
    else:
        Y_plot = [sum(run[i] for run in allY) / args.runs for i in range(len(X_inputs))]

    cycles = list(range(1, len(X_inputs) + 1))

    plt.figure(figsize=(9.5, 5.0))

    # Input X (different color automatically)
    plt.plot(
        cycles, X_inputs,
        marker="o", linewidth=2.5, markersize=9,
        markeredgewidth=2, markeredgecolor="white",
        label="Input X"
    )

    # Output Y (different color automatically)
    plt.plot(
        cycles, Y_plot,
        marker="s", linewidth=2.5, markersize=9,
        markeredgewidth=2, markeredgecolor="white",
        label="Output Y"
    )

    # Highlight markers
    plt.scatter(cycles, X_inputs, s=120, edgecolors="black", linewidths=1.2, zorder=5)
    plt.scatter(cycles, Y_plot,  s=120, edgecolors="black", linewidths=1.2, zorder=5)

    # Label every Y value above its point
    for x, y in zip(cycles, Y_plot):
        plt.annotate(
            f"{int(y)}" if abs(y - int(y)) < 1e-9 else f"{y:.2f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            va="bottom",
            fontsize=9
        )

    plt.xticks(cycles, [f"cycle {i}" for i in cycles])
    plt.xlabel("RGB cycle")
    plt.ylabel("Count")
    plt.title("Biquad filter over 5 RGB cycles")
    plt.grid(axis="y", linestyle=":", alpha=0.4)

    ymax = max(max(X_inputs), max(Y_plot))
    plt.ylim(0, ymax * 1.12)

    plt.legend(loc="upper left", frameon=False, ncol=2)
    plt.tight_layout()
    plt.savefig("hw2_biquad_rgb_same_axis.png", dpi=220, bbox_inches="tight")
    plt.show()
    print("Saved plot: hw2_biquad_rgb_same_axis.png")


if __name__ == "__main__":
    main()