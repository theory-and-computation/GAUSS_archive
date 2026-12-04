# GAUSS Archive

This repository contains scripts and examples for the **Gaussian Adaptive Uncertainty Sampling Scheme (GAUSS)**, an enhanced-sampling method that uses the posterior uncertainty of Gaussian process (GP) models to direct sampling toward underexplored regions of configurational space and assess convergence. GAUSS reconstructs free-energy surfaces from posterior energy distributions using a trained force kernel and noise model.

## GAUSS framework schematic

<p align="center">
  <img src="GAUSS_schematic.png" alt="Schematic of the GAUSS framework" width="600">
</p>

Collective variables, $\boldsymbol{\xi}$, are used to sample local thermodynamic forces (a). These forces train a Gaussian process ($\mathrm{GP}$), which jointly infers the free energy, $A(\boldsymbol{\xi})$, its associated bias forces, and the posterior variance, $\Sigma_A^2(\boldsymbol{\xi})$ (b). When the posterior variance is high, GAUSS applies an additional exploratory bias (c) to accelerate sampling; sampling continues until convergence (d).

## Simulation examples

This archive includes three examples of the GAUSS framework:

- **`1D_model_potential/`** — A model-potential example using Langevin dynamics to demonstrate GAUSS sampling and free-energy reconstruction.
- **`NAMD_alanine_dipeptide/`** — An enhanced-sampling workflow for solvated alanine dipeptide using NAMD.
- **`VASP_butane_hydrogenolysis/`** — A workflow for simulating butane hydrogenolysis on Ru using VASP, with biasing integrated into the simulation.

## Reference

Kamp, D.; Lee, S.; Phung, R.; Garcia, X.; Spencer, J.; Yu, A.; Lee, E. M. Y. “Adaptive Inference and Convergence of Free Energy Landscapes Using Non-Parametric Bayesian Enhanced Sampling.” *arXiv*, August 3, 2026. [https://doi.org/10.48550/arXiv.2608.02888](https://doi.org/10.48550/arXiv.2608.02888)
