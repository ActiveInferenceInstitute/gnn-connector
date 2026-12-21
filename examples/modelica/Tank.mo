model Tank
 input Real inflow;
 Real depth(start=0, fixed=true, unit="m");
 output Real level;
equation
 der(depth) = -depth + 2 * inflow;
 level = depth + 0.5 * inflow;
end Tank;
