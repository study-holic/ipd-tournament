# Iterated Prisoner's Dilemma Tournament

Group presentation for Mathematical Problem Solving, University of Manchester, first year. Group G10. A round-robin tournament over 11 strategies for the iterated Prisoner's Dilemma, followed by a replicator-dynamics model of what happens when the winners get to reproduce, run with and without implementation noise.

I wrote the Python in this repo. The presentation in `docs/` is joint work.

The interesting result isn't which strategy scored highest. It's that the strategy with the highest average payoff and the strategy that takes over the population are not the same one, and that adding a 5% chance of fumbling a move flips the whole ranking.

---

## 1. Setup

Standard payoff matrix, `T > R > P > S` and `2R > T + S`:

```
              opponent C    opponent D
     play C      (3, 3)        (0, 5)
     play D      (5, 0)        (1, 1)

     T = 5, R = 3, P = 1, S = 0
```

Every pair of strategies, including each against a copy of itself, plays 20 rounds per match, 200 times. Reported entries are average payoff per round. Strategies see the full history of the match but are reset between repetitions, and none of them knows the round count, which matters because one of them is built to exploit exactly that.

Two runs: noiseless, and 5% noise where each chosen move independently flips before it's played. Seed fixed at 1, so every number below reproduces exactly.

### Strategy pool

Ten from the standard literature plus one of ours:

| Strategy | Behaviour |
| --- | --- |
| Cooperate | Always C |
| Defect | Always D |
| Random | C or D with equal probability |
| TitForTat | C first, then copies the opponent's last move |
| TwoTitsForTat | Defects only after two consecutive opponent defections |
| TitFor2Tats | Defects only after two consecutive opponent defections |
| Grudger | Cooperates until the first defection, then defects forever |
| Prober | Opens D, C, C; if the opponent took both cooperations, defects forever, otherwise TitForTat |
| AverageCopier | Cooperates with probability equal to the opponent's historical cooperation rate |
| Tester | Alternates D and C while unpunished; switches to TitForTat on the first retaliation |
| **LogicalHunter** | Ours, described below |

Those two identical descriptions are not a typo. See section 5.

### LogicalHunter

Three phases:

1. **Rounds 1 to 18, opponent has never defected.** Cooperate. Nothing to gain from moving early.
2. **Rounds 19 and 20, opponent still has never defected.** Defect. Against Cooperate that's pure profit. Against a responsive cooperator like TitForTat the retaliation lands after the game ends, so it costs almost nothing.
3. **Opponent has defected at least once.** Compute `r = (opponent defections) / (rounds played)`. If `r ≥ 0.35`, treat them as random or defect-heavy and defect for the rest of the match. If `r < 0.35`, treat them as a retaliatory cooperator and play TitForTat.

The whole design is one bet: that in a fixed-length game with a known-ish horizon, the value in end-game defection is larger than the retaliation it provokes. Section 4 is about the conditions under which that bet stops paying.

---

## 2. Noiseless Results

Average payoff per round across the full round robin:

| Rank | Strategy | Avg payoff |
| --- | --- | --- |
| 1 | TitForTat | 2.6486 |
| 2 | LogicalHunter | 2.4737 |
| 3 | Grudger | 2.3946 |
| 4 | TwoTitsForTat | 2.3565 |
| 5 | TitFor2Tats | 2.3549 |
| 6 | Tester | 2.3319 |
| 7 | AverageCopier | 2.2935 |
| 8 | Cooperate | 2.1693 |
| 9 | Random | 2.1678 |
| 10 | Prober | 2.1078 |
| 11 | Defect | 1.7194 |

Defect finishing last is the headline finding of the entire IPD literature and it reproduces cleanly here. It wins every individual encounter it's in and still comes bottom, because winning encounters isn't what's being scored. Mutual defection pays 1 per round and mutual cooperation pays 3, so a strategy that can't sustain cooperation with anybody is capped far below one that can.

LogicalHunter lands second, roughly 0.175 per round behind TitForTat. The end-game defection wins it points against Cooperate and against the other unconditional cooperators, but it also costs. Against Grudger, defecting in round 19 buys one round of 5 and then Grudger never forgives, which in a 20-round match is nearly break-even. TitForTat's advantage is that it never pays the cost at all.

---

## 3. Replicator Dynamics

Discrete-time replicator dynamics on the payoff matrix, uniform initial population, 60 generations:

```
x_i(t+1) = x_i(t) · (A x)_i / (xᵀ A x)
```

Final shares, noiseless:

| Strategy | Share |
| --- | --- |
| LogicalHunter | 0.4354 |
| TitForTat | 0.2658 |
| Grudger | 0.0931 |
| TwoTitsForTat | 0.0780 |
| TitFor2Tats | 0.0776 |
| Cooperate | 0.0501 |
| Defect, Prober, Tester, AverageCopier | driven to extinction |

LogicalHunter takes 44% of the population despite finishing second on average payoff. That inversion is the most useful thing in the project. Average payoff is scored against a fixed uniform field. Replicator dynamics scores you against the field as it currently is, and the field changes. Early on, both LogicalHunter and TitForTat feed off the naive cooperators, and both grow. But LogicalHunter extracts strictly more from Cooperate than TitForTat does, so it grows faster, and by the time the exploitable strategies are gone it holds a lead that TitForTat can't claw back, because against each other the two are near-identical.

The word "dominant" needs care here. LogicalHunter dominates *this* pool. Its edge comes entirely from the presence of unconditional cooperators to farm, and every point of that edge is paid for by strategies that are being removed from the population as it runs. Put it in a pool without naive cooperators and the mechanism has nothing to work with.

---

## 4. Noise Changes The Answer

Same tournament with each move flipping 5% of the time. Final shares:

| Strategy | Share |
| --- | --- |
| TwoTitsForTat | 0.2650 |
| TitForTat | 0.2306 |
| TitFor2Tats | 0.2036 |
| LogicalHunter | 0.0465 |
| Grudger | 0.0004 |

LogicalHunter goes from 0.4354 to 0.0465. Grudger goes from 0.0931 to effectively zero. The forgiving strategies take over.

Both collapses have the same cause. Grudger's rule can't distinguish an intentional defection from a slip, so a single accidental D triggers permanent retaliation and a cooperative pairing worth 3 per round drops to 1 for the remaining rounds. Under 5% noise over 20 rounds that happens in most matches. LogicalHunter fails through the same door from the other side: its phase-1 condition is *the opponent has never defected*, and noise means almost nobody satisfies that for 18 straight rounds. The end-game exploitation it was built around mostly never triggers, and the classifier keeps firing on accidents rather than intent.

TwoTitsForTat and TitFor2Tats win because requiring two consecutive defections before retaliating filters single-slip noise almost perfectly.

The generalisable point, and the one I'd actually defend in an interview: LogicalHunter's edge was never robustness, it was a sharp conditional tuned to a clean environment. Strategies that condition on exact histories degrade badly when histories get corrupted, and strategies that condition on aggregates or require corroboration degrade gracefully. A 5% error rate is not a large perturbation, and it was enough to reverse the result completely.

---

## 5. What Went Wrong

**TwoTitsForTat and TitFor2Tats are the same strategy.** Look at the two classes: both return D only when the opponent's last two moves were both D. That's TitFor2Tats. TwoTitsForTat is supposed to be a different thing, responding to a single defection with *two* defections. It was mis-implemented and neither of us caught it during the presentation.

This matters for how the results are read. The pool is 10 distinct strategies, not 11. The two entries score 2.3565 and 2.3549, a gap of 0.0016 that is pure sampling noise between identical rules, and their near-identical replicator trajectories are an artefact rather than a finding. Worse, having two copies of the most noise-tolerant rule in the pool inflates the forgiving bloc's collective weight in section 4, so the noise result is real in direction but overstated in size.

I've deliberately not fixed it in the code. Every number in this README and in the presentation comes from this implementation, and quietly patching the class would leave a repo whose outputs don't match its own documentation. The bug is documented instead. Correcting it and rerunning is the obvious next piece of work.

**Nothing here has confidence intervals.** 200 repetitions per pairing, and I report differences to four decimal places without ever computing the standard error on them. The TitForTat-to-LogicalHunter gap of 0.175 is comfortably real. The TwoTitsForTat-to-TitFor2Tats gap of 0.0016 demonstrably isn't, since we now know they're the same rule. I had no principled way of telling those two cases apart at the time, which is a straightforward gap in the method.

**The 20-round horizon is doing more work than we admitted.** LogicalHunter's entire edge is two rounds of end-game defection out of 20, so 10% of the match is a phase whose value depends on the length being fixed and effectively known. Nothing in the presentation checks how the result moves at 50 or 100 rounds, where that phase shrinks to 4% or 2% and LogicalHunter converges towards plain TitForTat. Run it with `--rounds 100` and you can watch it happen.

**One output file was being written as `.c_`.** A typo in the extension meant the mean-scores table didn't open as a CSV. Fixed.

---

## 6. Reproducing

```bash
git clone https://github.com/study-holic/ipd-tournament
cd ipd-tournament
pip install -r requirements.txt
python gametheory.py
```

Runs from any working directory. Takes a few minutes at the default settings, since it's 121 pairings × 200 repetitions × 20 rounds twice over. Writes CSVs and figures to `outputs/`. Tested on Python 3.12 with numpy 2.4, pandas 3.0 and matplotlib 3.10.

Options:

```
--rounds        rounds per match                 (default: 20)
--reps          repetitions per pairing          (default: 200)
--noise         flip probability, noisy run      (default: 0.05)
--generations   replicator generations           (default: 60)
--seed          RNG seed                         (default: 1, the published figures)
--outdir        output directory                 (default: outputs/)
```

Seed 1 with the defaults reproduces every figure in this README to the last decimal place.

---

## 7. Repository Structure

```
ipd-tournament/
├── README.md
├── LICENSE                       (MIT)
├── .gitignore
├── requirements.txt
├── gametheory.py                 # strategies, tournament engine, replicator dynamics
├── docs/
│   └── ipd_presentation.pdf      # the group presentation
└── outputs/                      # regenerated on every run
    ├── ipd_payoff_matrix_200_noiseless.csv
    ├── ipd_payoff_matrix_200_noisy.csv
    ├── ipd_mean_scores_200_noiseless.csv
    ├── ipd_ecology_noiseless.csv
    ├── ipd_ecology_noisy.csv
    └── *.png
```

`docs/ipd_presentation.pdf` is the deck as delivered and predates the corrections in section 5. It also contains a closing section on four AI-authored strategies which no code in this repo produces and whose results I can't reproduce, so treat that part as presentation material rather than analysis. I've left the deck unedited because it's the group's joint work. Where the two disagree, this README and the output of `gametheory.py` are authoritative.

---

## 8. Tech Stack

- Python 3.12
- numpy for the RNG, the payoff matrix and the replicator iteration
- pandas for the result tables
- matplotlib, non-interactive backend so it runs headless

Strategies are plain classes over a small `Strategy` base with `move`, `record` and `reset`. Adding one is a subclass and a dictionary entry, which is most of why the pool grew as easily as it did.

---

## 9. Licence

MIT, see [`LICENSE`](LICENSE).
