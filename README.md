# GAUSS_archive

This repository holds the scripts to run the Gaussian, Adaptive, Uncertainty Sampling Scheme (GAUSS) (1). This is a new enhanced sampling method that leverages the posterior uncertainty of Gaussian Process (GP) models to adaptively bias sampling toward undersampled regions of the configurational space and define convergence for the overall simulation. This method reconstructs full free energy surfaces using the Energy posterior distributions, based on the trained force kernel and noise model. 

## Schematic of GAUSS Framework 

![Description of the image](GAUSS_schematic.png)

*(a) Local thermodynamic forces are sampled along predefined collective variables ($\boldsymbol{\xi}$) and (b) used as inputs to train a Gaussian process ($\mathcal{GP}$) to simultaneously infer the free energy $A(\boldsymbol{\xi})$, its associated bias forces, and its posterior variance $\Sigma^2_A(\boldsymbol{\xi})$. (c) High-uncertainty regions trigger an additional exploratory bias, and (d) accelerate sampling until convergence is reached*

This archive for the GAUSS framework development contains three simulation examples:

- **`1D_model_potential/`** — A model-potential example using Langevin dynamics to demonstrate GAUSS and free-energy reconstruction.
- **`NAMD_alanine_dipeptide/`** — A GAUSS enhanced-sampling workflow for solvated alanine dipeptide using NAMD.
- **`VASP_butane_hydrogenolysis/`** — A GAUSS workflow for simulating butane hydrogenolysis on Ru using VASP, with biasing integrated into the simulation.

The Arxiv for the paper can be found here: https://doi.org/10.48550/arXiv.2608.02888

(1) Kamp, D.; Lee, S.; Phung, R.; Garcia, X.; Spencer, J.; Yu, A.; Lee, E. M. Y. Adaptive Inference and Convergence of Free Energy Landscapes Using Non-Parametric Bayesian Enhanced Sampling. arXiv August 3, 2026. https://doi.org/10.48550/arXiv.2608.02888



