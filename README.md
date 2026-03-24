# LsmGrid: LsmGrid: A Data-Aware Neuroevolution Framework forDesigning Minimal Liquid State Machines

<div align="center">
  <img src="https://github.com/AndresRomoMoena/public_assets/blob/master/logo_lsmgrid.png?raw=true" width="500px">
</div>

## Introduction
This repository contains the source code of the experiments carried out to test LsmGrid, in the version submitted to Gecco 2026.
LsmGrid is a methodology, currently under development, for designing efficient and ultra-lightweight Liquid State Machines.

## Repository Organization
The repository is organized as follows:

- EBallena is the spiking neural network simulator. This is a preliminary version. A first complete version will be published shortly as a standalone Python library.
- Data is the module that manages the datasets. Pre-processing and loading of the datasets is performed here. FSDD requires that the .wav audio files be stored in a /Data/recordings folder. The .wav files can be downloaded from https://www.kaggle.com/datasets/joserzapata/free-spoken-digit-dataset-fsdd?resource=download.
- The Utils module contains functions used to parallelize the population evaluation, as well as functions for train/test evaluation and k-fold cross-validation.
- The LsmGrid module contains the functions related to the LsmGrid design methodology.
  - HC_GP.py contains the implemented Hill Climb-Genetic Programming optimization algorithm.
  - Partitions.py contains useful classes for representing grids as sets of cells or space partitions.
  - Methodology.py contains a class for evaluating grids using SNNs (with eBallena).
  - Utils.py contains the surrogate function and a function for generating random grids.
- The files final_experiment_fsdd.ipynb and final_experiment_tidigits.ipynb contain the code to run for the experiment.
- The file view_results.ipynb allows the results to be visualized.

Results are saved in .pickle files. It is necessary to run final_experiment_xx.ipynb to generate the final_experiment_xx.pickle file. The results presented in the paper are available in the repository.

## Code Aspects to Improve in Future Versions
- Incorporate the published version of SimBallena-rust.
- The surrogate function should be implemented in C or Rust.
- Time window activation should be implemented as an SNN circuit or via SimBallena-rust, not emulated with multiple simulations.

## Contact
Any questions or contributions can be sent to ai.romo.moena@upm.es