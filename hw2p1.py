#!/usr/bin/env python3
import math
import random
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class Reaction:
    name: str
    reactants: Dict[str, int]
    products: Dict[str, int]
    k: float


def comb(n: int, k: int) -> float:
    if n < k:
        return 0.0
    c = 1.0
    for i in range(k):
        c *= (n - i)
    return c / math.factorial(k)


def propensity(state: Dict[str, int], r: Reaction) -> float:
    """Mass-action propensity. Mostly stoich=1 here."""
    a = r.k
    for sp, nu in r.reactants.items():
        x = state.get(sp, 0)
        if x < nu:
            return 0.0
        a *= (x if nu == 1 else comb(x, nu))
    return a


def fire(state: Dict[str, int], r: Reaction) -> None:
    for sp, nu in r.reactants.items():
        state[sp] = state.get(sp, 0) - nu
    for sp, nu in r.products.items():
        state[sp] = state.get(sp, 0) + nu


def gillespie_until_stop(
    state: Dict[str, int],
    reactions: List[Reaction],
    rng: random.Random,
    stop_fn,
    max_events: int = 50_000_000
) -> Tuple[Dict[str, int], List[int], List[int]]:
    """
    Standard Gillespie SSA with a stop condition.
    We record A,B after each completed Fibonacci step (when steps_left decreases).
    """
    A_trace = [state.get("A", 0)]
    B_trace = [state.get("B", 0)]
    steps_prev = state.get("steps_left", 0)

    for _ in range(max_events):
        if stop_fn(state):
            break

        props = [propensity(state, r) for r in reactions]
        a0 = sum(props)
        if a0 <= 0.0:
            break

        # time step (not used for control here, but correct SSA)
        _dt = -math.log(max(rng.random(), 1e-15)) / a0

        # choose reaction
        pick = rng.random() * a0
        cum = 0.0
        chosen = reactions[-1]
        for r, ai in zip(reactions, props):
            cum += ai
            if pick <= cum:
                chosen = r
                break

        fire(state, chosen)

        # A Fibonacci step completes when steps_left decreases (RESET fired)
        if state["steps_left"] < steps_prev:
            A_trace.append(state["A"])
            B_trace.append(state["B"])
            steps_prev = state["steps_left"]

    return state, A_trace, B_trace


def build_fib_reactions():
    # Time-scale separation (homework-style k's)
    k_comp   = 10.0     # compute (forming SUM and B_hold)
    k_abs    = 0.001    # slow creation of AB_empty token
    k_ann    = 1000.0   # very fast annihilation if "not actually empty"
    k_switch = 1000.0   # fast switch g -> h once AB_empty survives
    k_commit = 1000.0   # fast commit to new A,B
    k_done   = 0.001    # slow creation of commit_done token
    k_reset  = 1000.0   # fast reset and decrement step

    return [
        # -------------------------
        # Compute phase (go indicator g)
        # -------------------------
        Reaction("C_A_to_SUM", {"A": 1, "g": 1}, {"SUM": 1, "g": 1}, k_comp),
        Reaction("C_B_to_SUM_hold", {"B": 1, "g": 1}, {"SUM": 1, "B_hold": 1, "g": 1}, k_comp),

        # -------------------------
        # Absence indicator for A,B depletion
        # AB_empty is produced slowly but annihilated instantly if A or B still exists
        # -------------------------
        Reaction("Make_AB_empty", {"steps_left": 1, "g": 1}, {"steps_left": 1, "g": 1, "AB_empty": 1}, k_abs),
        Reaction("Kill_AB_empty_if_A", {"AB_empty": 1, "A": 1}, {"A": 1}, k_ann),
        Reaction("Kill_AB_empty_if_B", {"AB_empty": 1, "B": 1}, {"B": 1}, k_ann),

        # -------------------------
        # Switch go indicator: compute -> commit
        # -------------------------
        Reaction("Switch_g_to_h", {"g": 1, "AB_empty": 1}, {"h": 1}, k_switch),

        # -------------------------
        # Commit phase (go indicator h)
        # A_next = old B (stored in B_hold)
        # B_next = old A + old B (stored in SUM)
        # -------------------------
        Reaction("Commit_A_from_B_hold", {"B_hold": 1, "h": 1}, {"A": 1, "h": 1}, k_commit),
        Reaction("Commit_B_from_SUM", {"SUM": 1, "h": 1}, {"B": 1, "h": 1}, k_commit),

        # -------------------------
        # Absence indicator for commit completion
        # commit_done is produced slowly but annihilated if SUM or B_hold still exists
        # -------------------------
        Reaction("Make_commit_done", {"steps_left": 1, "h": 1}, {"steps_left": 1, "h": 1, "commit_done": 1}, k_done),
        Reaction("Kill_done_if_SUM", {"commit_done": 1, "SUM": 1}, {"SUM": 1}, k_ann),
        Reaction("Kill_done_if_B_hold", {"commit_done": 1, "B_hold": 1}, {"B_hold": 1}, k_ann),

        # -------------------------
        # RESET: decrements steps_left by consuming it, returns to compute gate g
        # -------------------------
        Reaction("RESET_step", {"commit_done": 1, "h": 1, "steps_left": 1}, {"g": 1}, k_reset),
    ]


def fib_true(a: int, b: int, steps: int) -> Tuple[int, int]:
    for _ in range(steps):
        a, b = b, a + b
    return a, b


def run_case(A0: int, B0: int, steps: int, seed: int):
    rng = random.Random(seed)
    reactions = build_fib_reactions()

    # Initial state: registers + go indicator + step counter
    state = {
        "A": A0,
        "B": B0,
        "SUM": 0,
        "B_hold": 0,
        "AB_empty": 0,
        "commit_done": 0,
        "g": 1,         # go indicator for compute phase
        "h": 0,         # go indicator for commit phase
        "steps_left": steps
    }

    def stop_fn(st):
        # Stop right after final RESET completed and everything is clean.
        return (
            st["steps_left"] == 0
            and st.get("g", 0) == 1
            and st.get("h", 0) == 0
            and st.get("AB_empty", 0) == 0
            and st.get("commit_done", 0) == 0
            and st.get("SUM", 0) == 0
            and st.get("B_hold", 0) == 0
        )

    st_final, A_trace, B_trace = gillespie_until_stop(state, reactions, rng, stop_fn)
    return st_final, A_trace, B_trace


def plot_A_traces(A_01: List[int], A_37: List[int], out="fib_abs_indicator_kssa_clean.png"):
    steps = len(A_01) - 1
    xs = list(range(steps + 1))

    plt.figure(figsize=(10, 5))
    plt.plot(xs, A_01, marker="o", linewidth=2.5, markersize=9,
             markeredgewidth=2, markeredgecolor="white", label="A (start 0,1)")
    plt.plot(xs, A_37, marker="s", linewidth=2.5, markersize=9,
             markeredgewidth=2, markeredgecolor="white", label="A (start 3,7)")

    # Highlight final points
    plt.scatter([xs[-1]], [A_01[-1]], s=200, edgecolors="black", linewidths=1, zorder=5)
    plt.scatter([xs[-1]], [A_37[-1]], s=200, edgecolors="black", linewidths=1, zorder=5)
    plt.text(xs[-1] + 0.1, A_01[-1], f" {A_01[-1]}", ha="left", va="bottom")
    plt.text(xs[-1] + 0.1, A_37[-1], f" {A_37[-1]}", ha="left", va="top")

    plt.xlabel("Step")
    plt.ylabel("A register (Fibonacci value)")
    plt.title(f"Fibonacci sequence using CRN with go indicators g/h ({steps} steps)")
    plt.grid(axis="y", linestyle=":", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=220)
    plt.show()
    print(f"Saved plot: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    STEPS = args.steps

    # (0,1) => A12 = 144
    st01, A01, B01 = run_case(0, 1, STEPS, seed=args.seed)
    tA01, tB01 = fib_true(0, 1, STEPS)
    print(f"(0,1) after {STEPS} steps: A={st01['A']} (true {tA01}), B={st01['B']} (true {tB01})")

    # (3,7) => A12 = 1275
    st37, A37, B37 = run_case(3, 7, STEPS, seed=args.seed + 4)
    tA37, tB37 = fib_true(3, 7, STEPS)
    print(f"(3,7) after {STEPS} steps: A={st37['A']} (true {tA37}), B={st37['B']} (true {tB37})")

    plot_A_traces(A01, A37)