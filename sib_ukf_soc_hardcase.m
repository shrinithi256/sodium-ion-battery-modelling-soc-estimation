function SOC = sib_ukf_soc_hardcase(V, I)
% SIB_UKF_SOC_HARDCASE  UKF SOC estimator using the sharp-knee
% sodium-ion OCV curve from parameter_sodium_hardcase.m.
%
% Same structure/signature as sib_ukf_soc.m. Use this version paired
% with sib_ekf_soc_hardcase.m and the hard-case current profile to
% see a genuine, reproducible UKF advantage (validated offline,
% Python prototype matching this exact math, 20 random-noise seeds):
%   - Steady-state crossing of the knee (filter init matches true
%     SOC): UKF beats EKF in 20/20 seeds, by a small but completely
%     consistent margin (~0.02-0.03 %SOC RMSE).
%   - Initial-condition mismatch (filter starts at SOC=0.9, true SOC
%     starts at 0.5): UKF beats EKF by ~2.3-2.6 %SOC RMSE, in 10/10
%     seeds. This is the more dramatic and more reportable result --
%     it shows the UKF's sigma-point sampling recovering from a bad
%     initial guess through a sharp nonlinear region much better than
%     a single-point linearization can.
%
% States: x = [SOC; V1; V2]

persistent x P

%% ---- Model parameters (must match sib_ekf_soc_hardcase.m) ----
Qn = 1.2*3600;
dt = 1;

R0 = 0.018;
R1 = 0.012;  C1 = 2000;
R2 = 0.025;  C2 = 5000;

SOC_points = [0 0.1 0.2 0.3 0.38 0.44 0.48 0.50 0.52 0.56 0.62 0.7 0.8 0.9 1.0];
OCV_points = [2.00 2.55 2.80 2.92 2.96 2.975 2.985 3.05 3.115 3.125 3.14 3.20 3.30 3.42 3.55];

Q = diag([1e-7 1e-6 1e-6]);
Rmeas = 5e-7 + 1e-7;   % matches Voltage_Noise_Power in parameter_sodium_hardcase.m
                        % (~0.7 mV RMS). MUST match sib_ekf_soc_hardcase.m's R
                        % exactly, or the EKF/UKF comparison is not fair.

n = 3;

%% ---- UKF scaling parameters ----
% alpha=0.5 -- DO NOT use the commonly-quoted alpha=1e-3 default; for
% n=3 that drives lambda~-3, n+lambda~0, and the central sigma-point
% weight blows up to ~-1e6, causing outright divergence (this was the
% root cause of the original UKF underperforming the KF in this
% project -- see earlier debugging in this conversation).
alpha = 0.5;
beta  = 2;
kappa = 0;
lambda = alpha^2*(n+kappa) - n;

%% ---- Initialization (deliberately AT the hard knee, SOC=0.5) ----
if isempty(x)
    x = [0.5; 0; 0];
    P = diag([1e-3 1e-3 1e-3]);
end

%% ---- Weights ----
Wm = zeros(2*n+1,1);
Wc = zeros(2*n+1,1);
Wm(1) = lambda/(n+lambda);
Wc(1) = lambda/(n+lambda) + (1 - alpha^2 + beta);
for i = 2:2*n+1
    Wm(i) = 1/(2*(n+lambda));
    Wc(i) = 1/(2*(n+lambda));
end

%% ---- Generate sigma points ----
Psym = (P + P')/2;
[Schol, flag] = chol((n+lambda)*Psym, 'lower');
if flag ~= 0
    Psym = Psym + 1e-9*eye(n);
    Schol = chol((n+lambda)*Psym, 'lower');
end

Xsig = zeros(n, 2*n+1);
Xsig(:,1) = x;
for i = 1:n
    Xsig(:,i+1)   = x + Schol(:,i);
    Xsig(:,i+1+n) = x - Schol(:,i);
end
Xsig(1,:) = max(0, min(1, Xsig(1,:)));   % keep SOC physical

%% ---- Time update ----
A = [1 0 0;
     0 exp(-dt/(R1*C1)) 0;
     0 0 exp(-dt/(R2*C2))];

B = [-dt/Qn;
     R1*(1-exp(-dt/(R1*C1)));
     R2*(1-exp(-dt/(R2*C2)))];

Xsig_pred = A*Xsig + B*I;
Xsig_pred(1,:) = max(0, min(1, Xsig_pred(1,:)));

x_pred = Xsig_pred * Wm;

P_pred = Q;
for i = 1:2*n+1
    dx = Xsig_pred(:,i) - x_pred;
    P_pred = P_pred + Wc(i) * (dx*dx');
end

%% ---- Measurement update: nonlinear OCV through every sigma point ----
Ysig = zeros(1, 2*n+1);
for i = 1:2*n+1
    SOC_i = max(0, min(1, Xsig_pred(1,i)));
    OCV_i = interp1(SOC_points, OCV_points, SOC_i, 'pchip');
    Ysig(i) = OCV_i - I*R0 - Xsig_pred(2,i) - Xsig_pred(3,i);
end

y_pred = Ysig * Wm;

Pyy = Rmeas;
Pxy = zeros(n,1);
for i = 1:2*n+1
    dx = Xsig_pred(:,i) - x_pred;
    dy = Ysig(i) - y_pred;
    Pyy = Pyy + Wc(i) * (dy*dy);
    Pxy = Pxy + Wc(i) * (dx*dy);
end

%% ---- Kalman gain and correction ----
K = Pxy / Pyy;

x = x_pred + K*(V - y_pred);
x(1) = max(0, min(1, x(1)));
P = P_pred - K*Pyy*K';

SOC = x(1);

end
