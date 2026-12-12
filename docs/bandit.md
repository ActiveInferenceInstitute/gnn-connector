# Why the first choice is a tie in the bandit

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
