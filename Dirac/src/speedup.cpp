#include "mfem.hpp"

#include "dirac.hpp"
#include "solutions.hpp"

#include <iostream>
#include <iomanip>
#include <fstream>

int main(int argc, char **argv)
{
    // Initialize MPI and HYPRE
    mfem::Mpi::Init(argc, argv);
    mfem::Hypre::Init();
        
    int order = 1;
    int nRepetitions = 1;
    const char *meshFile = "../../meshes/sphere.vtk";
    const char *problemType = "T";
    const char *solutionName = "sincos";
    bool useRegularization = true;
    
    mfem::OptionsParser args (argc, argv);
    args.AddOption(&meshFile, "-m", "--mesh",
                   "Mesh file to use.");
    args.AddOption(&order, "-o", "--order",
                   "Finite element order (polynomial degree)");
    args.AddOption(&nRepetitions, "-r", "--repeat",
                   "Number of repetitions of timed solver call");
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
        
    std::ofstream file;
    if (mfem::Mpi::Root()) 
    { 
        std::string meshName (meshFile);
        const std::size_t lastSlash = meshName.rfind('/');
        const std::size_t lastDot   = meshName.rfind('.');
        meshName = meshName.substr(lastSlash + 1, lastDot - lastSlash - 1);
        
        // Append solution time and error to file
        const std::string filename ("../out/speedup/"
            + meshName
            + ((useRegularization) ? "_reg_" : "_ureg_")
            + solutionNameStr
            + "_P" + std::to_string(order)
            + "_" + problemType 
            + ".out"
        );
        // Open output file on root only
        file = std::ofstream(filename, std::ios::app);
        if (!file)
        {
            throw std::runtime_error("Failed to open output file");
        }
        // Write number of processes used
        const int np = mfem::Mpi::WorldSize();
        file << std::left << std::setw(3) << np;
    }
    
    double avgTime = 0.0;
    for (int i = 0; i < nRepetitions; ++i)
    {
        const double rtol = 1e-12;
        const double atol = 1e-24;
        const int maxIter = 5000;
        const double start = MPI::Wtime();
        mfem::ParGridFunction solution = dirac->solve(rtol, atol, maxIter);
        const double elapsed = MPI::Wtime() - start;
        
        avgTime += elapsed;
        
        // Report error and write elapsed time
        const double error = dirac->computeL2Error(solution);
        if (mfem::Mpi::Root())
        {
            std::cout << "L2 Error: " << error << '\n';
            // Write elapsed time of current run
            file << std::setw(8) << elapsed;
        }
    }
    avgTime /= static_cast<double>(nRepetitions);
    
    // Report average time taken
    if (mfem::Mpi::Root())
    {
        file << '\n';
        std::cout << "Avg. time: " << avgTime << " s\n";
    }
    
    // Cleanup
    delete dirac;
    
    return 0;
}
