# DGMethodDirac

Repository for Code of Master Thesis titled **Discontinuous Galerkin Method
for Dirac and Curl Operators**.

## Dependencies
- MFEM (see 'parallel build' in INSTALL): https://github.com/mfem/mfem/ (**needed** for Dirac solver)
- hypre: https://github.com/hypre-space/hypre (**needed** to build MFEM)
- METIS: https://github.com/mfem/tpls (metis-4.0.3.tar.gz, rename to metis-4.0/; **needed** to build MFEM)
- (Open) MPI (mpicxx, mpirun): https://www.open-mpi.org/ (**needed** to build MFEM)
- CMake (version >= 3.0): https://cmake.org/ (**needed** to build the individual programs)
- (optional) SymPy Python package: https://www.sympy.org/en/index.html (for running symbolic derivation of boundary field 'N' in Python)

## Build
Regarding MFEM, the simplest case would be to run
`sudo make install` in the build directory to install it
system-wide, thus making it easy for CMake to find it.
To build the DG Dirac solver along with all relevant programs using it,
navigate to the Dirac/ directory. Simply run `mkdir build; cd build; cmake ..`,
followed by `make` or `make <list of programs>` to compile the
respective programs.

Meaning of individual programs:
- **convergence**: Run convergence analysis w.r.t. manufactured solution and write results in out/convergence
- **manufactured**: Produce refined mesh and grid function output for given manufactured solution
- **solve**: Produce refined mesh and grid function output for given boundary data
- **speedup**: Time execution of Dirac solver and append result(s) to file in out/speedup
- **parameters**: Carry out simple parameter study for the parameters in boundary face field 'M' and write results in out/parameters

The unit testing program is found in Testing/, and can be compiled in the
same fashion as the programs in Dirac/. The configuration step will first
download GoogleTest from the GitHub repository.
