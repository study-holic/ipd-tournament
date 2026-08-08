"""
Iterated Prisoner's Dilemma round-robin tournament and replicator dynamics.

run: python gametheory.py
optional: python gametheory.py --reps 200 --rounds 20 --seed 1 --outdir outputs
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # headless: write figures to disk, never open a window
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser(description="IPD round-robin tournament + replicator dynamics")
ap.add_argument('--outdir', default=str(HERE / 'outputs'), help='where CSVs and figures go')
ap.add_argument('--rounds', type=int, default=20, help='rounds per match (default: 20)')
ap.add_argument('--reps', type=int, default=200, help='repetitions per pairing (default: 200)')
ap.add_argument('--noise', type=float, default=0.05, help='per-move flip probability for the noisy run')
ap.add_argument('--generations', type=int, default=60, help='replicator generations (default: 60)')
ap.add_argument('--seed', type=int, default=1, help='RNG seed (default: 1, the published figures)')
args = ap.parse_args()

OUT = Path(args.outdir)
OUT.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Basic IPD setup
# -----------------------------
C, D = "C", "D"
T, R, P, S = 5, 3, 1, 0  # payoff matrix entries

def payoff(a, b):
    if a == C and b == C:
        return R, R
    if a == C and b == D:
        return S, T
    if a == D and b == C:
        return T, S
    if a == D and b == D:
        return P, P
    raise ValueError("Bad actions")


# -----------------------------
# Strategy base class
# -----------------------------
class Strategy:
    def __init__(self):
        self.reset()

    def reset(self):
        self.history_self = []
        self.history_opp = []

    def move(self):
        raise NotImplementedError

    def record(self, my_move, opp_move):
        self.history_self.append(my_move)
        self.history_opp.append(opp_move)


# -----------------------------
# Standard strategies for the pool
# -----------------------------
class AlwaysCooperate(Strategy):
    def move(self):
        return C


class AlwaysDefect(Strategy):
    def move(self):
        return D


class RandomStrategy(Strategy):
    def move(self):
        return np.random.choice([C, D])


class TitForTat(Strategy):
    def move(self):
        if not self.history_opp:
            return C
        return self.history_opp[-1]


class TwoTitsForTat(Strategy):
    """Defect only if the opponent defected in BOTH of the last two rounds."""
    def move(self):
        if len(self.history_opp) < 2:
            return C
        if self.history_opp[-1] == D and self.history_opp[-2] == D:
            return D
        return C


class TitFor2Tats(Strategy):
    """Start with C,C ; afterwards defect only if the last two moves were D,D."""
    def move(self):
        if len(self.history_opp) < 2:
            return C
        if self.history_opp[-1] == D and self.history_opp[-2] == D:
            return D
        return C


class Grudger(Strategy):
    """Cooperate until the opponent defects once, then defect forever."""
    def reset(self):
        super().reset()
        self.grudge = False

    def move(self):
        return D if self.grudge else C

    def record(self, my_move, opp_move):
        super().record(my_move, opp_move)
        if opp_move == D:
            self.grudge = True


class Prober(Strategy):
    """
    D, C, C start; if opponent cooperated on rounds 2 and 3, defect forever.
    Otherwise play Tit-for-tat.
    """
    def move(self):
        if len(self.history_self) == 0:
            return D
        if len(self.history_self) in (1, 2):
            return C
        if len(self.history_opp) >= 3 and self.history_opp[1] == C and self.history_opp[2] == C:
            return D
        return self.history_opp[-1] if self.history_opp else C


class AverageCopier(Strategy):
    """
    First move random; then cooperates with probability equal to the
    opponent's historical cooperation ratio.
    """
    def move(self):
        if not self.history_opp:
            return np.random.choice([C, D])
        p = self.history_opp.count(C) / len(self.history_opp)
        return C if np.random.rand() < p else D


class Tester(Strategy):
    """
    Alternates D, C while the opponent keeps cooperating; if the opponent
    ever defects, switch to Tit-for-tat.
    """
    def __init__(self):
        super().__init__()
        self.testing = True

    def reset(self):
        super().reset()
        self.testing = True

    def move(self):
        if self.testing:
            # D on odd rounds (1,3,5,...) in 1-based numbering
            return D if len(self.history_self) % 2 == 0 else C
        # TFT phase
        if not self.history_opp:
            return C
        return self.history_opp[-1]

    def record(self, my_move, opp_move):
        super().record(my_move, opp_move)
        if self.testing and opp_move == D:
            self.testing = False


# -----------------------------
# Custom strategy: LogicalHunter
# -----------------------------
class LogicalHunter(Strategy):
    """
    Your custom strategy tuned to this 20-round tournament.

    - Start by always cooperating.
    - As long as the opponent has never defected:
        * Cooperate in rounds 1–18.
        * Defect in rounds 19–20 to exploit Always-Cooperate, but still
          get essentially equal long-run payoffs vs responsive cooperators.
    - Once any defection is seen:
        * Compute defection ratio r = (#D by opp) / (rounds played).
        * If r >= 0.35: opponent is random/defect-heavy -> always defect.
        * If r < 0.35: mostly cooperative but retaliatory -> copy last move
          (Tit-for-tat) to stabilise cooperation while protecting against exploitation.
    """
    def reset(self):
        super().reset()
        self.seen_defection = False

    def move(self):
        round_no = len(self.history_self) + 1  # 1-based index

        if D in self.history_opp:
            self.seen_defection = True

        # Phase 1: no defection seen yet
        if not self.seen_defection:
            if round_no <= 18:
                return C
            else:
                # Exploit perfectly nice opponents in the last two rounds
                return D

        # Phase 2: at least one defection observed
        total_rounds = len(self.history_opp)
        opp_defects = self.history_opp.count(D)
        r = opp_defects / total_rounds

        # Random / defect-heavy: best reply is to defect
        if r >= 0.35:
            return D

        # Mostly cooperative but retaliatory: use TFT
        if not self.history_opp:
            return C
        return self.history_opp[-1]


# -----------------------------
# Tournament engine
# -----------------------------
strategy_classes = {
    "Cooperate":      AlwaysCooperate,
    "Defect":         AlwaysDefect,
    "Random":         RandomStrategy,
    "TitForTat":      TitForTat,
    "TwoTitsForTat":  TwoTitsForTat,
    "TitFor2Tats":    TitFor2Tats,
    "Grudger":        Grudger,
    "Prober":         Prober,
    "AverageCopier":  AverageCopier,
    "Tester":         Tester,
    "LogicalHunter":  LogicalHunter,
}

def play_match(strat_a, strat_b, rounds=20, error_rate=0.0):
    """Play one IPD match and return (total_score_a, total_score_b)."""
    strat_a.reset()
    strat_b.reset()
    score_a = score_b = 0

    for _ in range(rounds):
        a = strat_a.move()
        b = strat_b.move()

        # implementation noise: with small probability, flip the chosen action
        if np.random.rand() < error_rate:
            a = C if a == D else D
        if np.random.rand() < error_rate:
            b = C if b == D else D

        pa, pb = payoff(a, b)
        score_a += pa
        score_b += pb

        strat_a.record(a, b)
        strat_b.record(b, a)

    return score_a, score_b


def tournament_matrix(rounds=20, repetitions=200, error_rate=0.0):
    """
    Run a full round-robin tournament.
    Entry (i,j) = average per-round payoff of strategy i vs strategy j.
    """
    names = list(strategy_classes.keys())
    n = len(names)
    mat = np.zeros((n, n))

    for i, name_i in enumerate(names):
        for j, name_j in enumerate(names):
            total = 0.0
            for _ in range(repetitions):
                s_i = strategy_classes[name_i]()
                s_j = strategy_classes[name_j]()
                score_i, score_j = play_match(s_i, s_j, rounds=rounds, error_rate=error_rate)
                total += score_i / rounds
            mat[i, j] = total / repetitions

    return pd.DataFrame(mat, index=names, columns=names)


# -----------------------------
# Run tournaments (no noise & noisy)
# -----------------------------
np.random.seed(args.seed)

base_df = tournament_matrix(rounds=args.rounds, repetitions=args.reps, error_rate=0.0)
noisy_df = tournament_matrix(rounds=args.rounds, repetitions=args.reps, error_rate=args.noise)

# Table of average payoffs (no noise)
mean_scores_noiseless = base_df.mean(axis=1).sort_values(ascending=False)
mean_scores_table = mean_scores_noiseless.to_frame(
    name="Avg payoff per round (no noise)"
)
print("Average tournament scores (no noise):")
print(mean_scores_table)
print()


# -----------------------------
# Extra: top-5 & bottom-5 pairings by joint payoff
# -----------------------------
names = list(strategy_classes.keys())
joint = base_df + base_df.T  # sum of both players' payoffs

pairs = []
for i in range(len(names)):
    for j in range(i, len(names)):
        pairs.append((names[i], names[j], joint.iloc[i, j]))

pairs_sorted = sorted(pairs, key=lambda x: x[2], reverse=True)
top5_pairs = pairs_sorted[:5]
bottom5_pairs = pairs_sorted[-5:]

print("Top 5 pairwise matchups by joint payoff (no noise):")
for a, b, val in top5_pairs:
    print(f"{a:15s} vs {b:15s}  -> joint avg = {val:.3f}")
print()

print("Bottom 5 pairwise matchups by joint payoff (no noise):")
for a, b, val in bottom5_pairs:
    print(f"{a:15s} vs {b:15s}  -> joint avg = {val:.3f}")
print()


# -----------------------------
# Ecological model (replicator dynamics)
# -----------------------------
def replicator_dynamics(payoff_df, steps=60):
    """
    Standard discrete-time replicator dynamics:
      x_i(t+1) = x_i(t) * (fitness_i / average_fitness)
    where fitness_i = (A x)_i.
    """
    A = payoff_df.values
    n = A.shape[0]
    x = np.ones(n) / n  # start with uniform population
    history = [x.copy()]

    for _ in range(steps):
        fitness = A.dot(x)
        avg_fit = (x * fitness).sum()
        x = x * fitness / avg_fit
        history.append(x.copy())

    return np.array(history)

eco_hist = replicator_dynamics(base_df, steps=args.generations)
eco_hist_noisy = replicator_dynamics(noisy_df, steps=args.generations)

final_noiseless = pd.Series(eco_hist[-1], index=names).sort_values(ascending=False)
final_noisy = pd.Series(eco_hist_noisy[-1], index=names).sort_values(ascending=False)

print("Final ecological shares (no noise):")
print(final_noiseless)
print()
print("Final ecological shares (5% noise):")
print(final_noisy)
print()


# -----------------------------
# Graphs
# -----------------------------

# 1) Heatmap of payoff matrix (no noise)
plt.figure(figsize=(8, 6))
im = plt.imshow(base_df.values, aspect="auto")
plt.xticks(range(len(names)), names, rotation=45, ha="right")
plt.yticks(range(len(names)), names)
plt.colorbar(im, label="Avg payoff per round")
plt.title(f"Average payoff matrix ({args.reps} sims, {args.rounds} rounds, no noise)")
plt.tight_layout()
plt.savefig(OUT / "payoff_matrix_heatmap.png", dpi=150)
plt.close()

# 2) Bar chart of average scores (no noise)
plt.figure(figsize=(7, 4))
mean_scores_noiseless.plot(kind="bar")
plt.ylabel("Avg payoff per round")
plt.title("Average tournament score by strategy (no noise)")
plt.tight_layout()
plt.savefig(OUT / "mean_scores_noiseless.png", dpi=150)
plt.close()

# 3) Ecological dynamics (noiseless)
plt.figure(figsize=(8, 6))
for i, name in enumerate(names):
    plt.plot(eco_hist[:, i], label=name)
plt.xlabel("Generation")
plt.ylabel("Population share")
plt.title("Ecological dynamics (noiseless)")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.savefig(OUT / "ecology_noiseless.png", dpi=150)
plt.close()

# 4) Ecological dynamics (5% noise)
plt.figure(figsize=(8, 6))
for i, name in enumerate(names):
    plt.plot(eco_hist_noisy[:, i], label=name)
plt.xlabel("Generation")
plt.ylabel("Population share")
plt.title(f"Ecological dynamics ({args.noise:.0%} noise)")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.savefig(OUT / "ecology_noisy.png", dpi=150)
plt.close()

# Save main data tables to CSV for use in LaTeX / Excel
tag = args.reps
base_df.to_csv(OUT / f"ipd_payoff_matrix_{tag}_noiseless.csv")
noisy_df.to_csv(OUT / f"ipd_payoff_matrix_{tag}_noisy.csv")
mean_scores_noiseless.to_csv(OUT / f"ipd_mean_scores_{tag}_noiseless.csv")

eco_cols = {"generation": np.arange(eco_hist.shape[0])}
eco_cols.update({n: eco_hist[:, i] for i, n in enumerate(names)})
pd.DataFrame(eco_cols).to_csv(OUT / "ipd_ecology_noiseless.csv", index=False)

eco_cols_noisy = {"generation": np.arange(eco_hist_noisy.shape[0])}
eco_cols_noisy.update({n: eco_hist_noisy[:, i] for i, n in enumerate(names)})
pd.DataFrame(eco_cols_noisy).to_csv(OUT / "ipd_ecology_noisy.csv", index=False)

print("all done, outputs in:", OUT)
