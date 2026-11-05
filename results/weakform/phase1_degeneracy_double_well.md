# Phase 1 (a0): the summed generator form with bump observables is degenerate (double_well, traj 459, dt = 0.002)

Rows: y_k = sum_n [psi_k(X_{n+1}) - psi_k(X_n)]/dt, regressors sum_n [psi_k' theta, psi_k'' phi](X_n).
The target telescopes: max_k |y_k - (psi_k(X_N) - psi_k(X_0))/dt| = 3.12e-11.

- ||y|| = 666, while the drift part alone of the true model gives ||M_b b_true|| = 3.93e+06 and the diffusion part ||M_S S_true|| = 3.97e+06: the two cancel (||M c_true - y|| = 7.13e+05).
- The zero model fits these rows better than the truth; the misfit grows linearly in the scale lambda of the true model (the truth's misfit is the martingale noise sum_n psi' sigma dW / dt): ||M (lambda c_true) - y|| = 666 (lambda = 0), 3.57e+05 (lambda = 0.5), 7.13e+05 (lambda = 1), 1.43e+06 (lambda = 2).
- Plain least squares on these rows: coefficient error ||c_hat - c_true|| / ||c_true|| = 1.12; singular values of the column-normalised M span 3 ... 1.8e-06.

So with one long stationary trajectory these rows only say 'the data are stationary'
(sum_n L psi(X_n) ~ 0, a homogeneous equation): least squares is pulled to c = 0, and even
a normalised version could not fix the overall scale of (b, Sigma) (nor, in 1-d, Sigma given
the stationary density). The paper avoids this by putting the test function on the left
point as a weight and keeping the increment as the observable (rows sum_n K_j(X_n) dX_n).
