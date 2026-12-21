"""Fit the Backwards-One-Body (BOB) merger-ringdown model to the psi4 sampled by the inspiral merger run.

BOB (McWilliams, PRL 122, 191102 (2019), arXiv:1810.00040) models the dominant psi4 mode near
and after its peak as

    |r psi4| = A_p sech((t - t_p) / tau)
    Omega^4  = Omega_0^4 + (Omega_QNM^4 - Omega_0^4) (1 + tanh((t - t_p) / tau)) / 2
    r psi4   = |r psi4| exp(-2 i int Omega dt + i phi_0)

The fit takes the z-axis probes (on the orbital axis only m = 2 reaches them), with t the
retarded time t - r. The amplitude fit gives t_p, A_p and tau; the frequency fit gives Omega_0
and Omega_QNM. Both are compared with the quasinormal mode of the remnant expected for an
equal-mass non-spinning merger (M_f ~ 0.952 M, a_f ~ 0.686, Berti, Cardoso & Will 2006):
tau ~ 11.6 M and Omega_QNM = omega_220 / 2 ~ 0.28 / M.

Reads <INPUT_DIR>/gw_probe_samples.npz and writes <INPUT_DIR>/bob_fit.png.
Run from demos/inspiral_merger with: python bob_fit.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import curve_fit


INPUT_DIR = Path("output_gw")  # output directory of the GW run (holds gw_probe_samples.npz)
PROBES = ["z-axis r=153", "z-axis r=204"]  # z-axis probes at 12 and 16 M (the 18 M probe sees boundary noise)
WINDOW = (-10.0, 30.0)         # fit window in M around the |psi4| peak (avoids junk radiation and late noise)
FINAL_MASS, FINAL_SPIN = 0.952, 0.686  # remnant of an equal-mass non-spinning merger (total M = 1)
# l = m = 2 fundamental quasinormal mode from the Berti, Cardoso & Will (2006) fits
OMEGA_220 = (1.5251 - 1.1568 * (1 - FINAL_SPIN)**0.1292) / FINAL_MASS
TAU_QNM = 2 * (0.7 + 1.4187 * (1 - FINAL_SPIN)**-0.4990) / OMEGA_220  # e-folding time 2Q/omega (M)
OMEGA_QNM = OMEGA_220 / 2      # BOB's late-time Omega (1/M)


def bob_amplitude(t, amplitude, t_peak, tau):
    """
    BOB amplitude |r psi4| = A_p sech((t - t_p) / tau).

    Args:
        t: retarded times (M)
        amplitude: peak amplitude A_p
        t_peak: peak time t_p (M)
        tau: e-folding time (M)

    Returns:
        Model amplitudes at t
    """
    return amplitude / np.cosh((t - t_peak) / tau)


def bob_frequency(t, omega_0, omega_qnm, t_peak, tau):
    """
    BOB frequency Omega (half the psi4 frequency) rising from Omega_0 to Omega_QNM.

    Args:
        t: retarded times (M)
        omega_0: early-time frequency Omega_0 (1/M)
        omega_qnm: late-time frequency Omega_QNM (1/M)
        t_peak, tau: peak time and e-folding time from the amplitude fit (M)

    Returns:
        Omega at t
    """
    return (omega_0**4 + (omega_qnm**4 - omega_0**4) * (1 + np.tanh((t - t_peak) / tau)) / 2) ** 0.25


def fit_probe(t, psi4):
    """
    Fit the BOB amplitude, frequency and phase to one probe's r psi4 inside WINDOW.

    Args:
        t: retarded times (M)
        psi4: complex r psi4 at those times

    Returns:
        Dict with the fit window mask, amplitude parameters, frequency parameters, measured
        Omega and the complex BOB model
    """
    amp, peak = np.abs(psi4), t[np.argmax(np.abs(psi4))]
    keep = (t > peak + WINDOW[0]) & (t < peak + WINDOW[1])
    (a_p, t_p, tau), _ = curve_fit(bob_amplitude, t[keep], amp[keep], p0=(amp.max(), peak, 10.0))
    omega = -np.gradient(np.unwrap(np.angle(psi4)), t) / 2  # psi4 ~ exp(-2 i Phi), Omega = dPhi/dt
    (w0, wq), _ = curve_fit(lambda s, w0, wq: bob_frequency(s, w0, wq, t_p, tau), t[keep], np.abs(omega[keep]), p0=(0.1, 0.3))
    phase = -2 * np.sign(np.median(omega[keep])) * cumulative_trapezoid(bob_frequency(t[keep], w0, wq, t_p, tau), t[keep], initial=0)
    phi_0 = np.angle(np.sum(psi4[keep] * np.exp(-1j * phase)))  # best constant phase offset
    model = bob_amplitude(t[keep], a_p, t_p, tau) * np.exp(1j * (phase + phi_0))
    return {"keep": keep, "A_p": a_p, "t_p": t_p, "tau": tau, "omega_0": w0, "omega_qnm": wq, "omega": np.abs(omega), "model": model}


if __name__ == "__main__":
    data = np.load(INPUT_DIR / "gw_probe_samples.npz")
    labels = list(data["labels"])
    print(f"Fitting BOB to {PROBES} from {INPUT_DIR / 'gw_probe_samples.npz'} ({len(data['t'])} samples)")
    fits = {}
    for label in PROBES:
        p = labels.index(label)
        r = data["radius"][p]
        t, psi4 = data["t"] - r, r * (data["strain"][:, p, 2] + 1j * data["strain"][:, p, 3])
        fits[label] = (t, psi4, fit_probe(t, psi4))
        f = fits[label][2]
        print(f"{label} ({r:.1f} M): t_p = {f['t_p']:.1f} M, A_p = {f['A_p']:.4f}, tau = {f['tau']:.2f} M "
              f"(predicted {TAU_QNM:.1f}), Omega_0 = {f['omega_0']:.3f}, Omega_QNM = {f['omega_qnm']:.3f} /M (predicted {OMEGA_QNM:.3f})")

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for (label, (t, psi4, f)), color in zip(fits.items(), ("C0", "C1")):
        k = f["keep"]
        ax[0].plot(t, psi4.real, color=color, lw=1, label=f"{label} data")
        ax[0].plot(t[k], f["model"].real, "--", color="k" if color == "C0" else "0.5", label=f"{label} BOB")
        ax[1].semilogy(t, np.abs(psi4), color=color, lw=1, label=f"{label} data")
        ax[1].semilogy(t[k], np.abs(f["model"]), "--", color="k" if color == "C0" else "0.5", label=rf"BOB $\tau$ = {f['tau']:.1f} M")
        ax[2].plot(t[k], f["omega"][k], color=color, lw=1, label=f"{label} data")
        ax[2].plot(t[k], bob_frequency(t[k], f["omega_0"], f["omega_qnm"], f["t_p"], f["tau"]), "--",
                   color="k" if color == "C0" else "0.5", label=rf"BOB $\Omega_{{QNM}}$ = {f['omega_qnm']:.3f}")
    ax[2].axhline(OMEGA_QNM, color="r", ls=":", label=rf"predicted $\Omega_{{QNM}}$ = {OMEGA_QNM:.3f}")
    ax[0].set(title=r"$r\,\mathrm{Re}\,\psi_4$", xlabel=r"$t - r$ (M)")
    ax[1].set(title=r"$r\,|\psi_4|$", xlabel=r"$t - r$ (M)", ylim=(1e-3, None))
    ax[2].set(title=r"$\Omega = -\frac{1}{2}\,\frac{d}{dt}\arg\psi_4$", xlabel=r"$t - r$ (M)", ylabel=r"$M\Omega$")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.suptitle("BOB merger-ringdown fit to the z-axis $\\psi_4$")
    fig.tight_layout()
    fig.savefig(INPUT_DIR / "bob_fit.png", dpi=150)
    print(f"Saved {INPUT_DIR / 'bob_fit.png'}")
