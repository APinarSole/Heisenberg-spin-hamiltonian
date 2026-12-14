# Heisenberg Spin Hamiltonian Simulator

A Python-based computational tool for investigating interacting quantum spin systems, magnetic anisotropy and exchange interactions through numerical diagonalization of Heisenberg spin Hamiltonians.

<p align="center">
  <img src="energies(1).png" width="700" alt="Calculated energy spectrum">
</p>

## Overview

This project was developed in the context of experimental research on molecular magnetism and atomic-scale spin sensing using scanning tunneling microscopy (STM).

The scripts calculate energy eigenvalues and eigenstate components for interacting quantum spin systems, allowing the investigation of their magnetic properties as a function of exchange coupling, magnetic anisotropy and external magnetic fields.

The implementation is intended for researchers and students interested in quantum magnetism, computational physics and numerical modelling of quantum systems.

## Features

- Two-spin and three-spin quantum systems.
- Integer and half-integer spin quantum numbers.
- Isotropic Heisenberg exchange interactions.
- Axial and transverse magnetic anisotropy.
- Three-dimensional external magnetic fields.
- Distance-dependent exchange coupling.
- Numerical diagonalization of quantum spin Hamiltonians.
- Visualization of energy spectra and eigenstate components.
- Analysis of ground-state and excited-state properties.

## Physical model

The spin Hamiltonian includes Zeeman, magnetic anisotropy and Heisenberg exchange contributions:

$$
H = H_Z + H_D + H_E + H_J
$$

### Zeeman interaction

$$
H_Z = g\mu_B \sum_i \mathbf{B}\cdot\mathbf{S}_i
$$

### Axial magnetic anisotropy

$$
H_D = \sum_i D_i S_{z,i}^{2}
$$

### Transverse magnetic anisotropy

$$
H_E = \sum_i E_i(S_{x,i}^{2}-S_{y,i}^{2})
$$

### Heisenberg exchange interaction

$$
H_J = \sum_{i \lt j} J_{ij}\mathbf{S}_i \cdot \mathbf{S}_j
$$

Within this sign convention:

- Positive exchange coupling favours antiferromagnetic alignment.
- Negative exchange coupling favours ferromagnetic alignment.

The three-spin model incorporates an exponential distance dependence for the exchange interactions:

$$
J_{ij}(z)=J_{ij}^{0}\exp(-z/a_{ij})
$$

## Computational methodology

Individual spin operators are constructed for the specified spin quantum numbers and expanded into the combined Hilbert space using Kronecker products.

The dimension of the combined Hilbert space is:

$$
d=\prod_{i=1}^{N}(2S_i+1)
$$

The resulting Hamiltonian matrix is numerically diagonalized using NumPy to obtain its energy eigenvalues and eigenvectors.

The energy spectrum is represented relative to the ground-state energy:

$$
\Delta E_n=E_n-E_0
$$

## Example results

### Energy spectrum

The calculated energy levels illustrate how the quantum states evolve with exchange coupling or interspin distance.

<p align="center">
  <img src="energies(1).png" width="700" alt="Energy levels of an interacting quantum spin system">
</p>

### Eigenstate components

The eigenstate visualization shows the coefficients of the quantum states in the product-spin basis.

<p align="center">
  <img src="eigenvectors(1).png" width="700" alt="Quantum eigenstate coefficient matrix">
</p>

## Installation

The scripts require Python 3 and the following scientific computing libraries:

- NumPy
- Matplotlib
- Pandas
- Seaborn

Install the dependencies using:

```bash
python -m pip install -r requirements.txt
```

## Usage

### Two-spin system

Run:

```bash
python heisenberg_python_2spins.py
```

The physical parameters can be modified directly at the beginning of the script.

Example:

```python
spin1 = 1
spin2 = 0.5

D1 = 4
D2 = 0
E1 = 0
E2 = 0

B = [0, 0, 0]
Jmax = 2
```

The script calculates the energy spectrum as a function of exchange coupling and displays the eigenstate components.

### Three-spin system

Run:

```bash
python heisenberg_python_3spin.py
```

The three-spin model includes independent exchange interactions between each pair of spins, with adjustable distance-dependent coupling parameters.

## Physical parameters

| Parameter | Description | Unit |
|---|---|---|
| spin1, spin2, spin3 | Spin quantum numbers | Dimensionless |
| D1, D2, D3 | Axial magnetic anisotropy | meV |
| E1, E2, E3 | Transverse magnetic anisotropy | meV |
| B | External magnetic field vector | T |
| Jmax | Final exchange coupling in the two-spin model | meV |
| J12, J23, J31 | Exchange coupling prefactors | meV |
| z | Interspin distance parameter | Arbitrary length unit |
| a1, a2, a3 | Characteristic exchange decay lengths | Same unit as z |

## Suggested numerical experiments

- Compare ferromagnetic and antiferromagnetic exchange interactions.
- Investigate the influence of axial magnetic anisotropy on the energy spectrum.
- Explore the Zeeman splitting under different magnetic field orientations.
- Study the evolution of quantum states as exchange coupling increases.
- Investigate competing exchange interactions in three-spin systems.
- Compare systems with different spin quantum numbers.

## Repository structure

| File | Description |
|---|---|
| `heisenberg_python_2spins.py` | Two-spin Hamiltonian simulation |
| `heisenberg_python_3spin.py` | Three-spin Hamiltonian simulation |
| `energies.png` | Example energy spectrum |
| `eigenvectors.png` | Example eigenstate visualization |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Git exclusion rules |
| `README.md` | Project documentation |

## Limitations

The implementation describes finite quantum spin systems using an effective spin Hamiltonian.

It does not explicitly model electronic structure, charge transport or electron cotunneling.

The computational cost increases with the dimension of the combined Hilbert space.

The original implementation rounds eigenvalues and retains the real parts of eigenvector coefficients. Consequently, the displayed coefficients should not be interpreted as a complete representation of general complex quantum eigenstates.

## Scientific context

This project is related to research on quantum magnetism, molecular spin sensors and strongly correlated nanographenes.

Related publication:

[Highly entangled polyradical nanographene with coexisting strong correlation and topological frustration](https://doi.org/10.1038/s41557-024-01453-9)

Nature Chemistry 16, 938–944 (2024).

A more advanced implementation incorporating electron cotunneling is available in the related [Nickelocene Spin Sensor repository](https://github.com/ManishMitharwall/Nickelocene_Spin_Sensor).

## Author

Andrés Pinar Solé, PhD

Experimental physics, quantum magnetism, numerical modelling and scientific computing.

[GitHub profile](https://github.com/APinarSole) | [Personal website](https://andrespinarsole.wordpress.com/)
