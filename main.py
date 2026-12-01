from model import run_case
import numpy as np
import matplotlib.pyplot as plt
from physics import compute_fopt_slope, compute_snr_threshold, mc_delta_rho


def etape1_dichotomie():
    r_min = 10.0
    r_max = 30.0
    k = 0.0
    u_k = 0.0

    while abs(k - 1.0) > u_k : #on s'arrête quand kinfini est à moins d'un écart-type de 1
        r_mid = (r_min + r_max) / 2
        k, u_k = run_case(r_mid, with_tallies=False)

        if k > 1.0:
            r_min = r_mid
        else:
            r_max = r_mid

    print("Rapport critique trouvé :", round(r_mid, 4)) 
    return r_mid


def etape2_reference(r_c): #calcule les données de référence
    ref_data = run_case(r_c, with_tallies=True)
    res_fopt = compute_fopt_slope(ref_data)
    bruit, delta_min = compute_snr_threshold(ref_data["u_k"], ref_data["k_eff"], res_fopt["alpha"])

    print("données de référence calculées")
    print("k_eff(0) =", round(ref_data["k_eff"], 5), "+/-", round(ref_data["u_k"], 5))
    print("Flux adjoint =", np.round(res_fopt["phi_adj"], 3))
    print("Seuil delta_min =", round(delta_min, 6))
    return ref_data, res_fopt


def etape3_balayage(r_c, ref_data, res_fopt):
    print("début du balayage :")
    # 30 valeurs de delta en échelle logarithmique de 1e-4 à 1.0
    deltas = np.logspace(-4, 0, 30)

    k_ref = ref_data["k_eff"]
    u_k_ref = ref_data["u_k"]
    alpha = res_fopt["alpha"]

    drho_mc = []
    u_drho_mc = []
    drho_fopt = []
    snr = []

    for delta in deltas:
        # Perturbation : N_238(delta) = (1 + delta) * N_238(0) -> r(delta) = (1 + delta) * r_c
        r_pert = r_c * (1.0 + delta)
        k_pert, u_k_pert = run_case(r_pert, with_tallies=False)

        # Réactivité Monte Carlo et incertitude propagée (Eq. 10)
        d_mc, u_mc = mc_delta_rho(k_pert, u_k_pert, k_ref, u_k_ref)

        # Prédiction linéaire FOPT (Eq. 8) et rapport signal sur bruit (Eq. 11)
        d_fopt = alpha * delta
        rapport_snr = abs(d_fopt) / u_mc

        drho_mc.append(d_mc)
        u_drho_mc.append(u_mc)
        drho_fopt.append(d_fopt)
        snr.append(rapport_snr)

        print("delta =", round(delta, 5), "| MC =", round(d_mc * 1e5, 1), "+/-", round(u_mc * 1e5, 1), "pcm | FOPT =", round(d_fopt * 1e5, 1), "pcm")

    resultats = {
        "deltas": deltas,
        "drho_mc": np.array(drho_mc),
        "u_drho_mc": np.array(u_drho_mc),
        "drho_fopt": np.array(drho_fopt),
        "snr": np.array(snr),
    }
    return resultats


def etape4_graphiques(res, ref_data, res_fopt):
    alpha = res_fopt["alpha"]
    bruit, delta_min = compute_snr_threshold(ref_data["u_k"], ref_data["k_eff"], alpha) #seuil définit à partir de la configuration de référence

    deltas = res["deltas"]
    drho_mc = np.array(res["drho_mc"]) * 1e5      # en pcm
    u_mc = np.array(res["u_drho_mc"]) * 1e5       # en pcm
    drho_fopt = np.array(res["drho_fopt"]) * 1e5  # en pcm
    err_rel = np.abs(drho_mc - drho_fopt) / np.abs(drho_mc) * 100  # en %
    bruit_pcm = bruit * 1e5

    m_zoom = deltas <= 2e-2
    m_large = deltas >= 2.5e-3
    m_err = deltas >= 1.3e-3

    # Figure 1 : Comparaison FOPT vs OpenMC (2 sous-graphiques)
    plt.figure(figsize=(12, 5))

    # 1. À gauche : zoom sur les petites perturbations
    plt.subplot(1, 2, 1)
    plt.axhspan(-bruit_pcm, bruit_pcm, color="gray", alpha=0.2, label="Bruit MC (±" + str(round(bruit_pcm)) + " pcm)")
    plt.axhline(0, color="black", linestyle=":")
    plt.axvline(delta_min, color="green", linestyle=":", label="Seuil SNR = 1")
    plt.semilogx(deltas[m_zoom], drho_fopt[m_zoom], "--", color="red", label="FOPT (1er ordre)")
    plt.errorbar(deltas[m_zoom], drho_mc[m_zoom], yerr=u_mc[m_zoom], fmt="o", capsize=3, label="OpenMC")
    plt.xlabel("Perturbation relative δ")
    plt.ylabel("Variation de réactivité Δρ (pcm)")
    plt.title("Petites perturbations (plancher de bruit)")
    plt.grid(True, which="both", linestyle=":", alpha=0.5)
    plt.legend()

    # 2. À droite : grandes perturbations jusqu'à delta = 1
    plt.subplot(1, 2, 2)
    plt.semilogx(deltas[m_large], drho_fopt[m_large], "--", color="red", label="FOPT (1er ordre)")
    plt.errorbar(deltas[m_large], drho_mc[m_large], yerr=u_mc[m_large], fmt="o", capsize=3, label="OpenMC")
    plt.xlabel("Perturbation relative δ")
    plt.ylabel("Variation de réactivité Δρ (pcm)")
    plt.title("Grandes perturbations (effets non-linéaires)")
    plt.grid(True, which="both", linestyle=":", alpha=0.5)
    plt.legend()

    plt.tight_layout()
    plt.savefig("comparaison_fopt_mc.png", dpi=300)
    plt.close()

    # Figure 2 : Écart relatif en % 
    plt.figure(figsize=(8, 5))
    plt.semilogx(deltas[m_err], err_rel[m_err], "s-")
    plt.xlabel("Perturbation relative δ")
    plt.ylabel("Écart relatif (%)")
    plt.title("Écart relatif entre FOPT et OpenMC")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("ecart_relatif_non_linearite.png", dpi=300)
    plt.close()

    # Figure 3 : Décomposition physique de la pente FOPT alpha
    termes = ["Fission rapide", "Absorption", "Ralentissement", "Total α"]
    valeurs = [
        res_fopt["alpha_fiss"] * 1e5,
        res_fopt["alpha_abs"] * 1e5,
        res_fopt["alpha_scat"] * 1e5,
        res_fopt["alpha"] * 1e5,
    ]
    couleurs = ["tab:green", "tab:red", "tab:orange", "#1f4e78"]

    plt.figure(figsize=(7.5, 4.5))
    bars = plt.bar(termes, valeurs, color=couleurs, width=0.55)
    plt.axhline(0, color="black", linewidth=0.9)
    plt.ylabel("Contribution à la pente α (pcm)")
    plt.title("Décomposition physique de la sensibilité FOPT")
    plt.grid(True, axis="y", linestyle=":", alpha=0.6)

    for bar, val in zip(bars, valeurs):
        offset = 1800 if val >= 0 else -3800
        plt.text(bar.get_x() + bar.get_width() / 2, val + offset, f"{val:+.0f}", ha="center", fontsize=9.5)

    plt.ylim(-63000, 38000)
    plt.tight_layout()
    plt.savefig("decomposition_alpha.png", dpi=300)
    plt.close()