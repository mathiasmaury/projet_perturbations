import numpy as np
import openmc

# 
# Configuration des données nucléaires
openmc.config["cross_sections"] = (
    "/root/openmc_projects/openmc_data/endfb-viii.1-hdf5/cross_sections.xml"
)

# Constantes physiques du système de référence
N_U235 = 0.0025  # Densité atomique constante de l'U-235 [at/(b·cm)]
E_CUT = 1.0e6    # Seuil de coupure à deux groupes : 1.0 MeV [eV]

def build_base_model(ratio_r, seed=1):
    """
    Construit le matériau, la géométrie 0D réfléchissante et les paramètres MC
    pour un rapport atomique r = N_U238 / N_U235 donné 
    """
    # 1. Milieu homogène binaire U-235 / U-238 à 293.6 K
    fuel = openmc.Material()
    fuel.set_density("sum") #somme des densités individuelles
    fuel.temperature = 293.6
    fuel.add_nuclide("U235", N_U235)
    fuel.add_nuclide("U238", ratio_r * N_U235)

    # 2. Boîte cubique entourée de parois réflectives (milieu infini 0D sans fuites)
    box = openmc.model.RectangularParallelepiped(
    -5.0, 5.0, -5.0, 5.0, -5.0, 5.0, boundary_type="reflective")
    cell = openmc.Cell(fill=fuel, region=-box)
    geom = openmc.Geometry([cell])

    # 3. Paramètres de simulation Monte Carlo
    settings = openmc.Settings()
    settings.particles = 120000
    settings.inactive = 25
    settings.batches = 150
    settings.seed = seed

    return geom, openmc.Materials([fuel]), settings


def build_tallies():

    tallies = openmc.Tallies()

    # Filtres d'énergie incidente et sortante (bornes en eV) et range dans deux groupes d'énergie
    efilt = openmc.EnergyFilter([1e-5, E_CUT, 2.0e7]) #règle de tri sur énergie incidente
    efilt_out = openmc.EnergyoutFilter([1e-5, E_CUT, 2.0e7]) #règle de tri sur énergie sortante

    # 1. Flux intégré par groupe (Phi_g)
    t_flux = openmc.Tally(name="flux")
    t_flux.filters = [efilt]
    t_flux.scores = ["flux"] #donne le flux par groupe d'énergie incidente

    # 2. Taux d'absorption et de production par fission (énergie incidente)
    t_rx = openmc.Tally(name="rx")
    t_rx.filters = [efilt]
    t_rx.nuclides = ["U235", "U238"]
    t_rx.scores = ["absorption", "nu-fission"] 

    # 3. Compteur de transfert par diffusion (matrice de ralentissement g -> g')
    t_scat = openmc.Tally(name="scat")
    t_scat.filters = [efilt, efilt_out]
    t_scat.nuclides = ["U235", "U238"]
    t_scat.scores = ["nu-scatter"]
    """
    Le croisement [efilt, efilt_out] génère un tableau 2x2 par isotope,
    où l'entrée [1, 0]  représente le taux de réaction
    associé aux neutrons qui ont à la fois
    une énergie incidente dans l'intervalle haut [1 MeV, 20 MeV] (groupe 1)
    et une énergie sortante dans l'intervalle bas [1e-5 eV, 1 MeV] (groupe 2) ce qui
    donne directement le taux de ralentissement R_{1->2}^{(i)} en 
    divisant par le flux du groupe 1.
    """
    # 4. Spectre d'émission de fission (énergie sortante uniquement)
    t_chi = openmc.Tally(name="chi")
    t_chi.filters = [efilt_out]
    t_chi.scores = ["nu-fission"] #taux de production de neutrons par fission naissant dans chaque groupe

    tallies.extend([t_flux, t_rx, t_scat, t_chi])
    return tallies


def run_case(ratio_r, seed=1, with_tallies=False): #on garde seed=1 pour la reproductibilité
    """
    Lance une simulation OpenMC pour un rapport atomique r donné.
    Si with_tallies=True, condense également les sections efficaces à 2 groupes
    autour de Ec = 1.0 MeV selon l'Équation (2)
    """
    geom, mats, settings = build_base_model(ratio_r, seed=seed)

    if with_tallies:
        model = openmc.Model(geometry=geom, materials=mats, settings=settings, tallies=build_tallies())
    else:
        model = openmc.Model(geometry=geom, materials=mats, settings=settings)

    sp_path = model.run(output=False) #retourne le chemin d'accès vers le fichier HDF5 des résultats

    with openmc.StatePoint(sp_path) as sp: #garantit la fermeture du fichier HDF5 après lecture
        k_eff = float(sp.keff.nominal_value)
        u_k = float(sp.keff.std_dev)

        if not with_tallies:
            return k_eff, u_k

        # Extraction et réordonnancement (OpenMC : index 0 = bas, index 1 = haut)
        """
        .mean renvoie par défaut un tableau 3D de forme 
        (nombre_total_de_bins, nombre_de_nuclides, nombre_de_scores)
        """
        flux_raw = sp.get_tally(name="flux").mean.ravel() #récupère [phi_1,phi_2]
        phi_1, phi_2 = float(flux_raw[1]), float(flux_raw[0]) #renumérotation des indices
        phi = np.array([phi_1, phi_2])

        # Spectre de fission normalisé chi_1 + chi_2 = 1
        chi_raw = sp.get_tally(name="chi").mean.ravel()
        chi_1, chi_2 = float(chi_raw[1]), float(chi_raw[0]) 
        chi = np.array([chi_1, chi_2]) / (chi_1 + chi_2) #on normalise le taux de production de neutrons par fission pour obtenir le spectre d'émission

        # Taux de réaction par isotope
        rx_mean = sp.get_tally(name="rx").mean
        # Taux de transfert : shape (2 groupes in, 2 groupes out, 2 isotopes)
        scat_mean = sp.get_tally(name="scat").mean.reshape((2, 2, 2))

        # Condensation en sections efficaces macroscopiques (Équation 2 : Sigma = R / Phi_g)
        data = {
            "k_eff": k_eff,
            "u_k": u_k,
            "phi": phi,
            "chi": chi,
        }

        for idx, nuc in enumerate(["U235", "U238"]): #parcours index des nucléides et les nucléides
            # Index énergie : 1 -> Groupe 1 (> 1 MeV), 0 -> Groupe 2 (<= 1 MeV)
            # Score : 0 -> "absorption", 1 -> "nu-fission"
           
           # extraction des taux de réaction et de transfert
            R_a1 = rx_mean[1, idx, 0]
            R_a2 = rx_mean[0, idx, 0]
            R_nuf1 = rx_mean[1, idx, 1]
            R_nuf2 = rx_mean[0, idx, 1]
            R_12 = scat_mean[1, 0, idx]

            #Condensation en sections efficaces macroscopiques (Sigma = R / Phi_g)
            sig_a1 = R_a1 / phi_1
            sig_a2 = R_a2 / phi_2
            nusig_f1 = R_nuf1 / phi_1
            nusig_f2 = R_nuf2 / phi_2
            sig_12 = R_12 / phi_1

            data[nuc] = {
                "sig_a": np.array([sig_a1, sig_a2]),
                "nusig_f": np.array([nusig_f1, nusig_f2]),
                "sig_12": float(sig_12),
            }

        return data


"""
data = {
    "k_eff": float,                   # Facteur de multiplication effectif nominal
    "u_k": float,                     # Écart-type statistique sur k_eff
    "phi": np.array([phi_1, phi_2]),  # Flux intégré [Groupe 1 (> 1 MeV), Groupe 2 (<= 1 MeV)]
    "chi": np.array([chi_1, chi_2]),  # Spectre d'émission de fission normalisé [chi_1, chi_2]
    
    "U235": {
        "sig_a": np.array([sig_a1, sig_a2]),       # Section macroscopique d'absorption [cm^-1]
        "nusig_f": np.array([nusig_f1, nusig_f2]), # Production par fission [cm^-1]
        "sig_12": float,                           # Ralentissement Groupe 1 -> Groupe 2 [cm^-1]
    },
    
    "U238": {
        "sig_a": np.array([sig_a1, sig_a2]),       # Section macroscopique d'absorption [cm^-1]
        "nusig_f": np.array([nusig_f1, nusig_f2]), # Production par fission [cm^-1]
        "sig_12": float,                           # Ralentissement Groupe 1 -> Groupe 2 [cm^-1]
    },
}
"""
