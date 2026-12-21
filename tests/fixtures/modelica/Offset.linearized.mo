model linearized_model "Offset"
  parameter Integer n = 1 "number of states";
  parameter Integer m = 1 "number of inputs";
  parameter Integer p = 1 "number of outputs";

  parameter Real x0[n] = {0};
  parameter Real u0[m] = {0};

  parameter Real A[n, n] =
	[-2];

  parameter Real B[n, m] =
	[1];

  parameter Real C[p, n] =
	[1.000000001354202];

  parameter Real D[p, m] =
	[0];


  Real x[n](start=x0);
  input Real u[m](start=u0);
  output Real y[p];

  Real 'x_x' = x[1];
  Real 'u_u' = u[1];
  Real 'y_y' = y[1];
equation
  der(x) = A * x + B * u;
  y = C * x + D * u;
end linearized_model;
