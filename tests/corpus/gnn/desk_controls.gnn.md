<!-- SPDX-FileCopyrightText: 2026 Active Inference Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Desk controls

## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1

## ModelName
Desk controls

## ModelAnnotation
A lamp has two brightness settings and a dial has three positions.
The same button changes both. Each readout observes one control.

## StateSpaceBlock
s_f1[2,1,type=float]
s_f2[3,1,type=float]
o_f1[2,1,type=int]
o_f2[3,1,type=int]
u[1,type=int]
A_f1[2,2,type=float]
A_f2[3,3,type=float]
B_f1[2,2,2,type=float]
B_f2[2,3,3,type=float]
C_f1[2,type=float]
C_f2[3,type=float]
D_f1[2,type=float]
D_f2[3,type=float]

## Connections
D_f1>s_f1
D_f2>s_f2
s_f1-A_f1
s_f2-A_f2
A_f1-o_f1
A_f2-o_f2
s_f1-B_f1
s_f2-B_f2
u>B_f1
u>B_f2

## InitialParameterization
A_f1={(0.9,0.2),(0.1,0.8)}
A_f2={(1.0,0.0,0.0),(0.0,1.0,0.0),(0.0,0.0,1.0)}
B_f1={((1.0,0.2),(0.0,0.8)),((0.0,0.8),(1.0,0.2))}
B_f2={
  ((1.0,0.0,0.0),(0.0,1.0,0.0),(0.0,0.0,1.0)),
  ((0.0,1.0,0.0),(0.0,0.0,1.0),(1.0,0.0,0.0))
}
C_f1={(0.0,1.0)}
C_f2={(1.0,0.0,-1.0)}
D_f1={(0.6,0.4)}
D_f2={(0.1,0.2,0.7)}

## Time
Dynamic
Discrete
ModelTimeHorizon=5

## ActInfOntologyAnnotation
s_f1=HiddenState
s_f2=HiddenState
o_f1=Observation
o_f2=Observation
u=Action
A_f1=LikelihoodMatrix
A_f2=LikelihoodMatrix
B_f1=TransitionMatrix
B_f2=TransitionMatrix
C_f1=LogPreferenceVector
C_f2=LogPreferenceVector
D_f1=PriorOverHiddenStates
D_f2=PriorOverHiddenStates

## ModelParameters
num_factors: 2
num_actions: 2
num_timesteps: 5
b_tensor_order_f1: next_state_previous_state_action
b_tensor_order_f2: action_previous_state_next_state

## Footer
An original example of a shared control.
