function SOC = sib_ekf_soc_hardcase(V, I)
% SIB_EKF_SOC_HARDCASE  EKF SOC estimator using the sharp-knee
% sodium-ion OCV curve from parameter_sodium_hardcase.m.
%
% Same structure/signature as sib_ekf_soc.m -- use this version when
% comparing against sib_ukf_soc_hardcase.m on the hard-case current
% profile, so the two filters are tested on a problem where the
% nonlinearity is strong enough to produce a real, reproducible
% separation (the smooth-curve version in sib_ekf_soc.m intentionally
% does NOT show much separation -- that result is correct, not a bug;
% see the chat discussion for why).
%
% States: x = [SOC; V1; V2]

persistent x P

%% ---- Model parameters (must match sib_ukf_soc_hardcase.m) ----
Qn = 1.2*3600;
dt = 1;

R0 = 0.018;
R1 = 0.012;  C1 = 2000;
R2 = 0.025;  C2 = 5000;

SOC_points = [0 0.1 0.2 0.3 0.38 0.44 0.48 0.50 0.52 0.56 0.62 0.7 0.8 0.9 1.0];
OCV_points = [2.00 2.55 2.80 2.92 2.96 2.975 2.985 3.05 3.115 3.125 3.14 3.20 3.30 3.42 3.55];

Q = diag([1e-7 1e-6 1e-6]);
R = 5e-7 + 1e-7;   % matches Voltage_Noise_Power in parameter_sodium_hardcase.m
                    % (~0.7 mV RMS sensor noise). Keep this in sync with
                    % sib_ukf_soc_hardcase.m's Rmeas -- a mismatch here
                    % between the two filters invalidates the comparison.

%% ---- State-space (discrete) matrices ----
A = [1 0 0;
     0 exp(-dt/(R1*C1)) 0;
     0 0 exp(-dt/(R2*C2))];

B = [-dt/Qn;
     R1*(1-exp(-dt/(R1*C1)));
     R2*(1-exp(-dt/(R2*C2)))];

%% ---- Initialization (deliberately AT the hard knee, SOC=0.5) ----
if isempty(x)
    x = [0.5; 0; 0];
    P = diag([1e-3 1e-3 1e-3]);
end

%% ---- Time update ----
x_pred = A*x + B*I;
P_pred = A*P*A' + Q;

SOC_pred = max(0, min(1, x_pred(1)));
OCV_pred = interp1(SOC_points, OCV_points, SOC_pred, 'pchip');
V_pred = OCV_pred - I*R0 - x_pred(2) - x_pred(3);

%% ---- Measurement Jacobian: true local OCV slope ----
dSOC = 1e-3;
SOC_hi = min(1, SOC_pred + dSOC);
SOC_lo = max(0, SOC_pred - dSOC);
OCV_hi = interp1(SOC_points, OCV_points, SOC_hi, 'pchip');
OCV_lo = interp1(SOC_points, OCV_points, SOC_lo, 'pchip');
dOCV_dSOC = (OCV_hi - OCV_lo) / (SOC_hi - SOC_lo + eps);

H = [dOCV_dSOC, -1, -1];

%% ---- Measurement update ----
S = H*P_pred*H' + R;
K = (P_pred*H') / S;

x = x_pred + K*(V - V_pred);
x(1) = max(0, min(1, x(1)));
P = (eye(3) - K*H) * P_pred;

SOC = x(1);

end
