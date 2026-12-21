<!-- SPDX-FileCopyrightText: 2026 Active Inference Institute -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Two instrument needles

## GNNSection
ActInfContinuous

## GNNVersionAndFlags
GNN v1

## ModelName
Two instrument needles

## ModelAnnotation
Two independent gauges track offset and drift in discrete time.

## StateSpaceBlock
s_f1[2,1,type=float]
s_f2[2,1,type=float]
o_f1[2,1,type=float]
o_f2[2,1,type=float]
F_f1[2,2,type=float]
H_f1[2,2,type=float]
Q_f1[2,2,type=float]
R_f1[2,2,type=float]
prior_mean_f1[2,type=float]
prior_cov_f1[2,2,type=float]
F_f2[2,2,type=float]
H_f2[2,2,type=float]
Q_f2[2,2,type=float]
R_f2[2,2,type=float]
prior_mean_f2[2,type=float]
prior_cov_f2[2,2,type=float]

## Connections
prior_mean_f1>s_f1
prior_mean_f2>s_f2
s_f1-F_f1
s_f2-F_f2
s_f1-H_f1
s_f2-H_f2
H_f1-o_f1
H_f2-o_f2

## InitialParameterization
F_f1={(0.9,0.1),(0.0,0.8)}
H_f1={(1.0,0.0),(0.0,1.0)}
Q_f1={(0.02,0.0),(0.0,0.01)}
R_f1={(0.03,0.0),(0.0,0.04)}
prior_mean_f1={(0.0,1.0)}
prior_cov_f1={(0.5,0.0),(0.0,0.5)}
F_f2={(0.8,0.2),(0.0,0.75)}
H_f2={(1.0,0.0),(0.0,0.9)}
Q_f2={(0.03,0.0),(0.0,0.02)}
R_f2={(0.04,0.0),(0.0,0.05)}
prior_mean_f2={(1.0,0.0)}
prior_cov_f2={(0.3,0.0),(0.0,0.2)}

## Time
Dynamic
Discrete
ModelTimeHorizon=4

## ActInfOntologyAnnotation
s_f1=HiddenState
s_f2=HiddenState
o_f1=Observation
o_f2=Observation

## ModelParameters
num_factors: 2
num_timesteps: 4
dt: 1.0
random_seed: 7

## Footer
An original example of independent linear Gaussian systems.
