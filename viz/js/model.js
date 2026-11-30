// M0/M1 exact solutions, as in notebooks/TMEsim_baseline.ipynb (Eq. 1, 3, 4). Time in h, rates in h^-1.
// Each population: n(t) = n0 * exp((r - kappa*rho*(1+p)) t), with p = 0 for non-targeting (S) cells.
export function expectedCount(n0, t, { r, kappa, rho, p }) {
  return n0 * Math.exp((r - kappa * rho * (1 + p)) * t);
}

// Per-cell killing hazard (h^-1) that the agent simulation must reproduce on average.
export function killHazard({ kappa, rho, p }) {
  return kappa * rho * (1 + p);
}
