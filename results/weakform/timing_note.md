**Lorenz timing is wall clock, and the machine was idle for most of the run.**
* The reduced run (10 trajectories in parallel, 6 Δt) took 42 h of wall clock. The machine was idle for 37.7 h of that, so the compute time was about 5 h.
* That is roughly 18,000 s per trajectory for 6 Δt. The strong form needs 1,592 s for all 20 Δt.
* Per Δt, the weak form is therefore about 38× more expensive on Lorenz.
* Almost all of that cost is MIOSR on the WF1 diffusion paths. Their O(Δt) bias makes them run to k = 12 with p = 35. Those solves produce most of the 80–140 sixty-second timeouts per trajectory.
* On the double well the weak form costs about 1.3× the strong form. On Van der Pol it costs about 0.3×, because its paths stop earlier.
