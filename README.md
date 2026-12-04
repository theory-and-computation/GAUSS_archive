# GAUSS_archive

This repository holds the scripts to run the Gaussian, Adaptive, Uncertainty Sampling Scheme (GAUSS) (1). This is a new enhanced sampling method that leverages the posterior uncertainty of Gaussian Process (GP) models to adaptively bias sampling toward undersampled regions of the configurational space and define convergence for the overall simulation. This method reconstructs full free energy surfaces using the Energy posterior distributions, based on the trained force kernel and noise model. 

## 
Figure
![Description of the image](path/to/image.png)

*Add a caption for the image here.*

This archive for the GAUSS framework development contains three simulation examples:

- **`1D_model_potential/`** — A model-potential example using Langevin dynamics to demonstrate GAUSS and free-energy reconstruction.
- **`NAMD_alanine_dipeptide/`** — A GAUSS enhanced-sampling workflow for solvated alanine dipeptide using NAMD.
- **`VASP_butane_hydrogenolysis/`** — A GAUSS workflow for simulating butane hydrogenolysis on Ru using VASP, with biasing integrated into the simulation.

The Arxiv for the paper can be found here: https://doi.org/10.48550/arXiv.2608.02888

(1) Kamp, D.; Lee, S.; Phung, R.; Garcia, X.; Spencer, J.; Yu, A.; Lee, E. M. Y. Adaptive Inference and Convergence of Free Energy Landscapes Using Non-Parametric Bayesian Enhanced Sampling. arXiv August 3, 2026. https://doi.org/10.48550/arXiv.2608.02888



