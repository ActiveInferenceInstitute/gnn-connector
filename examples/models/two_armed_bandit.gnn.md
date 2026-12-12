# GNN-Connector example: two-armed bandit

## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1

## ModelName
Two-Armed Bandit

## ModelAnnotation
An original GNN-Connector example (not copied from GNN). One of two slot machines
pays more often (context L or R, fixed for a session). The hidden state is the
context and the machine last played: L_start, L_left, L_right, R_start, R_left,
R_right. The agent chooses left (0) or right (1) and observes none (0), loss (1)
or win (2); the rich machine wins with probability 0.8, the other with 0.2. It is
the task model behind examples/bids/bandit and examples/psychopy/bandit.psyexp.

## StateSpaceBlock
A[3,6,type=float]      # Likelihood: outcome given context and machine
B[6,6,2,type=float]    # Transitions: next state, previous state, action
C[3,type=float]        # Log-preferences over outcomes
D[6,type=float]        # Prior over the initial state
s[6,1,type=float]      # Context and machine last played
o[3,1,type=int]        # Outcome: none, loss, win
u[1,type=int]          # Action: left, right
π[2,type=float]        # Policy over actions
G[π,type=float]        # Expected free energy per policy
t[1,type=int]          # Discrete time step (one trial)

## Connections
D>s
s-A
A-o
s-B
C>G
G>π
π>u
u>B

## InitialParameterization
A={
  (1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
  (0.0, 0.2, 0.8, 0.0, 0.8, 0.2),
  (0.0, 0.8, 0.2, 0.0, 0.2, 0.8)
}

# B is stored as (next_state, previous_state, action).
B={
  ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
  ((1.0, 0.0), (1.0, 0.0), (1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
  ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
  ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
  ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (1.0, 0.0)),
  ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0))
}

C={(0.0, -1.0, 1.0)}

D={(0.5, 0.0, 0.0, 0.5, 0.0, 0.0)}

## Equations
# qs = softmax(ln A[o,:] + ln (B[:,:,u] qs_prev)); G(π) = risk + ambiguity

## Time
Time=t
Dynamic
Discrete
ModelTimeHorizon=8

## ActInfOntologyAnnotation
A=LikelihoodMatrix
B=TransitionMatrix
C=LogPreferenceVector
D=PriorOverHiddenStates
s=HiddenState
o=Observation
u=Action
π=PolicyVector
G=ExpectedFreeEnergy
t=Time

## ModelParameters
num_hidden_states: 6
num_obs: 3
num_actions: 2
num_timesteps: 8
b_tensor_order: next_state_previous_state_action

## Footer
Two-Armed Bandit v1 - GNN-Connector example model (Apache-2.0).

## Signature
Unsigned example.
