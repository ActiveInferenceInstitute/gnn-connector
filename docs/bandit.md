# When does planning change the first choice?

In the public model, both arms induce the same distribution of future beliefs.
The best immediate choice stays optimal at every horizon. A [second example](#a-two-trial-reversal)
changes the likelihoods and shows why a longer horizon can reverse a strict preference.

## The symmetric bandit

The [two-action bandit](../examples/models/two_armed_bandit.gnn.md) hides which
arm pays more often. Let `p` be the probability that the left arm is better.
The likelihood of a win is `w = (1 + 3p)/5` on the left and `1 − w` on the right.
After either choice the model assigns zero probability to the initial
no-observation symbol.

On the first trial the prior is uniform. Both actions have a 50% chance of
winning. After a left win the probability of the left context rises to 4/5.
A right loss gives the same update. Either observation multiplies the odds of
the left context by four. A left loss or right win divides those odds by four.

## Which policy minimizes the eight-trial score?

Consider an adaptive policy with one observation after each of eight choices.
Minimize the expected sum of one-step scores, with no discount, terminal cost
or action penalty. Each score is the KL divergence of predicted outcomes from
the softmax of the model's log preferences, plus the expected conditional
outcome entropy. Use natural logarithms and retain all three preference entries,
including the initial symbol.

Write `h` for binary entropy. With `Z = 1 + exp(−1) + exp(1)`, the two equivalent
ways to compute the left action's score are

```text
Information = h(w) − h(4/5)
G(left)     = KL((0, 1−w, w) || softmax(0, −1, 1)) + h(4/5)
            = log Z + 1 − 2w − Information
```

Replacing `w` by `1 − w` leaves the information unchanged. More strongly,
switching arms just exchanges which outcome produces each posterior, with its
probability. The hidden context stays fixed. The previous choice has no effect
on the next trial's likelihood after a new action. Any continuation value
depending on the next belief therefore has the same expectation for both choices.
In the Bellman recursion the difference at every horizon reduces to

```text
G(right) − G(left) = (6/5)(2p − 1).
```

Choose left above 1/2 and right below 1/2. At equality either choice is optimal.
The check breaks ties to the left. This proof uses the symmetric likelihood,
the transition axes and the specified additive objective. It does not extend
to an arbitrary open-loop policy score or a bandit where exploration can
change the quality of future information.

## Reproduce the calculation

Run `./run.sh gnn` in the source checkout with the default pinned v6.0.0
reader. The [calculation](../scripts/bandit_check.py) reads the extracted
matrices and rejects a change to the assumptions above. It propagates rational
probability mass through 36 decision points indexed by trial and belief,
ending at nine possible beliefs. It checks both score expressions at every
point and verifies the cumulative information against the reduction in entropy.

| Quantity over eight choices | Result |
| --- | ---: |
| Expected wins | 882139/156250 |
| Expected information about the context | 0.6181512931 nats |
| Expected cumulative score | 7.3513172225 nats |

The test suite also sums the probabilities of every binary outcome sequence
under each possible context and checks expected wins exactly. This is a
calculation on the input model. The [measured round trips](gallery.md) concern separate
structural projections.

## A two-trial reversal

Keep the same fixed context, uniform prior, log preferences and additive score.
Change only the win probabilities for this mathematical example. The published
GNN file and the reader check above still use the original likelihoods.

| Action | Win in context 1 | Win in context 0 | Belief after the outcome |
| --- | ---: | ---: | --- |
| Reveal | 1 | 0 | A win identifies context 1 and a loss identifies context 0. |
| Safe | 7/8 | 7/8 | Either outcome leaves the prior unchanged. |

At a fixed horizon of H trials, minimizing expected cumulative G is equivalent
to maximizing **twice the expected wins plus expected information**. The two
quantities sum to the constant H(log Z + 1). Information is measured in nats.
A first revelation earns log 2 nats. Once the context is known, no further
observation can add information.

| Trials | Policy | Expected wins | Information | Twice wins plus information |
| ---: | --- | ---: | ---: | ---: |
| 1 | Safe | 7/8 | 0 | 7/4 |
| 1 | Reveal | 1/2 | log 2 | 1 + log 2 |
| 2 | Safe twice | 7/4 | 0 | 7/2 |
| 2 | Reveal, then choose by context | 23/16 | log 2 | 23/8 + log 2 |

With one trial, **choose Safe**. Its advantage is 3/4 − log 2.
A first Safe leaves that same decision on the second trial.
With two trials, **choose Reveal**. After a win repeat Reveal, and after a
loss choose Safe. This improves the expected two-trial score by log 2 − 5/8,
about 0.06815 nats, even though the expected number of wins falls.

Both signs follow without rounding. Integrate the strictly convex function
1/x from 1 to 2. Its midpoint and trapezoid estimates give
2/3 < log 2 < 3/4. Two trials are the shortest possible horizon for a
reversal because the one-trial optimum is the immediate choice by definition.

### The threshold at any horizon

Let Safe pay with probability r in both contexts, where 0 ≤ r ≤ 1.
The following values use the same maximization objective.

```text
Always choose Safe             2Hr
Reveal now and use the result  1 + log 2 + (H − 1)(1 + r)
```

Before revelation, Safe observations carry no information. A policy that
waits k trials before revealing can earn at most the second value minus
k(1 − r). Each delay replaces an informed trial worth 1 + r on average
with a Safe trial worth 2r. This also bounds policies whose waiting time
depends on Safe outcomes, since the time is independent of the context and
each Safe choice has expected value 2r given the past.

Thus **Reveal is strictly optimal first when r < (H + log 2)/(H + 1)**.
Above the threshold Safe is optimal, and at equality both actions are optimal.
For r = 7/8, the threshold crosses this rate between the first and second
horizons. The conclusion relies on perfect revelation, a static context and conditionally
independent trials given the context and the selected action.

### Reproduce the comparison

```sh
python scripts/bandit_check.py
./run.sh test -k 'asymmetric or revelation'
```

The standalone script uses only the Python standard library. It computes the
two Bellman scores using the same risk and ambiguity calculation as the GNN
example, and checks their signs with rational bounds. The tests independently
sum all outcome histories under all eight deterministic two-trial policies.
They also compare the threshold with backward induction for 17 evenly spaced
rates from 0 to 1 and horizons from one to eight.
