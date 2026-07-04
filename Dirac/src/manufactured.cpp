#include "mfem.hpp"

#include "dirac.hpp"
#include "solutions.hpp"

#include <iostream>

int main(int argc, char **argv)
{
    // Initialize MPI and HYPRE
    mfem::Mpi::Init(argc, argv);
    mfem::Hypre::Init();
        
    int order = 1;
    const char *meshFile = "../../meshes/escher.mesh";
    const char *problemType = "T";
    const char *solutionName = "quadratic";
    bool useRegularization = true;
    
    mfem::OptionsParser args (argc, argv);
    args.AddOption(&meshFile, "-m", "--mesh",
                   "Mesh file to use.");
    args.AddOption(&order, "-o", "--order",
                   "Finite element order (polynomial degree)");
    args.AddOption(&problemType, "-p", "--problem",
                   "Boundary value problem type, either (T) or (R)");
    args.AddOption(&solutionName, "-s", "--solution",
                   "Name of manufactured solution: linear, quadratic, ...");
    args.AddOption(&useRegularization, "-reg", "--regularize",
                   "-ureg", "--unregularize",
                   "Whether or not to use regularization terms to ensure "
                   "positivity of underlying Friedrichs' system");
    args.Parse();
    
    if (!args.Good())
    {
       if (mfem::Mpi::Root())
       {
          args.PrintUsage(std::cout);
       }
       return 1;
    }
    if (mfem::Mpi::Root())
    {
       args.PrintOptions(std::cout);
    }
    
    const bool isProblemT = std::strncmp(problemType, "T", 1) == 0;
    const bool isProblemR = std::strncmp(problemType, "R", 1) == 0;
    if (!isProblemT && !isProblemR)
    {
        if (mfem::Mpi::Root())
        {
            std::cerr << "Error: Unrecognized problem type " 
                      << "'" << problemType << "'" << '\n';
            std::cerr << "Expected either 'T' or 'R'\n";
        }
        return 1;
    }
    
    const std::string solutionNameStr (solutionName);
    // Check if given solution has been registered
    if (!DiracFactory<DiracSolution>::checkRegistered(solutionNameStr))
    {
        if (mfem::Mpi::Root())
        {
            std::cerr << "Error: solution with name " << solutionNameStr
                      << " either does not exist, or has not been registered\n";
            DiracFactory<DiracSolution>::printRegisteredClasses(std::cerr);
        }
        return 1;
    }
    
    mfem::Mesh mesh (meshFile, 1, 1);
    mfem::ParMesh pmesh (MPI_COMM_WORLD, mesh);
    mesh.Clear();
    {
        const int refinementLevels = 2;
        for (int i = 0; i < refinementLevels; ++i)
        {
            pmesh.UniformRefinement();
        }
    }
    
    DGDirac *dirac = nullptr;
    auto *manufactured = DiracFactory<DiracSolution>::createInstance(solutionNameStr);
    if (isProblemT)
    {
        dirac = new DGDiracT(&pmesh, manufactured, order, useRegularization);
    }
    else  // isProblemR == true
    {
        dirac = new DGDiracR(&pmesh, manufactured, order, useRegularization);
    }
    
    const double rtol = 1e-12;
    const double atol = 1e-24;
    const int maxIter = 5000;
    const double start = MPI::Wtime();
    mfem::ParGridFunction solution = dirac->solve(rtol, atol, maxIter);
    const double end = MPI::Wtime();
    
    // Report error and compute exact solution
    const double error = dirac->computeL2Error(solution, true);
    if (mfem::Mpi::Root())
    {
        std::cout << "L2 error: " << error << '\n';
        std::cout << "Elapsed: " << (end - start) << " s\n";
    }
    // Save solution to file
    solution.Save("solution.gf", 8);
    pmesh.Save("refined.mesh", 8);
    
    // Cleanup
    delete dirac;
    
    return 0;
}
