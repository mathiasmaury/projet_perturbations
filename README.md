# Théorie des perturbations et simulation Monte Carlo ($^{238}\text{U}$ en spectre rapide)

Comparaison entre la théorie des perturbations au premier ordre (FOPT) et des simulations Monte Carlo (OpenMC) sur un milieu infini homogène $^{235}\text{U}/^{238}\text{U}$.

L'ensemble de la méthodologie, de la formulation mathématique et de l'analyse des résultats est détaillé dans le rapport **`projet_perturbations.pdf`**.

## Fichiers du dépôt

- `model.py` : définition de la géométrie 0D réflective, des matériaux et des tallies OpenMC.
- `physics.py` : condensation à deux groupes, calcul du flux adjoint et de la pente de sensibilité FOPT.
- `main.py` : recherche du rapport critique par dichotomie, calcul de référence et tracé des figures.
- `run_simulation.py` : exécution des simulations sur l'ensemble des perturbations $\delta$.
- `projet_perturbations.pdf` : rapport complet de l'étude.
- `*.png` : graphiques de résultats générés.
