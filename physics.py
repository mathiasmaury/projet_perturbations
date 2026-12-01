import numpy as np


def compute_fopt_slope(data):
    """
    Calcule analytiquement le flux adjoint (Eq. 5) et la pente de perturbation
    au premier ordre alpha = d(rho)/d(delta) décomposée en trois contributions
    physiques (Eq. 8).
    """
    # Flux direct de référence Phi_0 = [Phi_1,0, Phi_2,0] et spectre chi
    phi_1, phi_2 = data["phi"]
    chi_1, chi_2 = data["chi"]

    # Sections efficaces macroscopiques par isotope à delta = 0
    sig_a_235 = data["U235"]["sig_a"]
    nusig_f_235 = data["U235"]["nusig_f"]
    sig_12_235 = data["U235"]["sig_12"]

    sig_a_238 = data["U238"]["sig_a"]
    nusig_f_238 = data["U238"]["nusig_f"]
    sig_12_238 = data["U238"]["sig_12"]

    # Sections efficaces macroscopiques totales du mélange critique (delta = 0)
    sig_a1 = sig_a_235[0] + sig_a_238[0]
    sig_a2 = sig_a_235[1] + sig_a_238[1]
    nusig_f1 = nusig_f_235[0] + nusig_f_238[0]
    nusig_f2 = nusig_f_235[1] + nusig_f_238[1]
    sig_12 = sig_12_235 + sig_12_238

    # 1. Solution analytique du flux adjoint (Eq. 5) en fixant Phi_2+ = 1.0
    phi2_adj = 1.0
    ratio_adj = (sig_a2 / (sig_a1 + sig_12)) * (nusig_f1 / nusig_f2) + (sig_12 / (sig_a1 + sig_12))
    phi1_adj = ratio_adj * phi2_adj

    # Importance moyenne d'un neutron émis par fission : Phi_f+
    phi_f_adj = chi_1 * phi1_adj + chi_2 * phi2_adj

    # 2. Dénominateur de normalisation <Phi_0+, P_0 Phi_0> (Eq. 8)
    denom = phi_f_adj * (nusig_f1 * phi_1 + nusig_f2 * phi_2)

    # 3. Décomposition de la pente alpha en trois termes physiques (Eq. 8)
    alpha_fiss = (phi_f_adj * (nusig_f_238[0] * phi_1 + nusig_f_238[1] * phi_2)) / denom
    alpha_abs = -(phi1_adj * sig_a_238[0] * phi_1 + phi2_adj * sig_a_238[1] * phi_2) / denom
    alpha_scat = -((phi1_adj - phi2_adj) * sig_12_238 * phi_1) / denom

    alpha = alpha_fiss + alpha_abs + alpha_scat

    return {
        "alpha": float(alpha),
        "alpha_fiss": float(alpha_fiss),
        "alpha_abs": float(alpha_abs),
        "alpha_scat": float(alpha_scat),
        "phi_adj": np.array([phi1_adj, phi2_adj]),
    }

def mc_reactivity_and_uncertainty(k_eff, u_k):
    """
    Calcule la réactivité rho = (k - 1)/k et son incertitude u_rho = u_k / k^2 (Eq. 9).
    """
    rho = (k_eff - 1.0) / k_eff
    u_rho = u_k / (k_eff ** 2)
    return float(rho), float(u_rho)


def mc_delta_rho(k_pert, u_k_pert, k_ref, u_k_ref):
    """
    Calcule la variation directe Monte Carlo Delta_rho_MC(delta) = rho(delta) - rho(0)
    et son incertitude propagée u_{Delta_rho} = sqrt(u_rho(delta)^2 + u_rho(0)^2) (Eq. 10).
    """
    rho_pert, u_rho_pert = mc_reactivity_and_uncertainty(k_pert, u_k_pert)
    rho_ref, u_rho_ref = mc_reactivity_and_uncertainty(k_ref, u_k_ref)

    d_rho = rho_pert - rho_ref
    u_d_rho = np.sqrt(u_rho_pert ** 2 + u_rho_ref ** 2)
    return float(d_rho), float(u_d_rho)


def compute_snr_threshold(u_k_ref, k_ref, alpha):
    """
    Calcule le plancher de bruit asymptotique u_bar = sqrt(2) * u_rho(0)
    et le seuil de discernabilité delta_min = u_bar / |alpha| pour SNR = 1 (Eq. 11).
    """
    _, u_rho_ref = mc_reactivity_and_uncertainty(k_ref, u_k_ref)
    noise_floor = np.sqrt(2.0) * u_rho_ref
    delta_min = noise_floor / abs(alpha)
    return float(noise_floor), float(delta_min)