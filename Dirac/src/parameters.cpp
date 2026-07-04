#include "mfem.hpp"

#include "dirac.hpp"
#include "solutions.hpp"

#include <iostream>
#include <iomanip>
#include <cstring>  // strncmp

int main(int argc, char **argv)
{
    // Initialize MPI and HYPRE
    mfem::Mpi::Init(argc, argv);  // calls MPI_Finalize at program exit
    mfem::Hypre::Init();          // calls Finalize for HYPRE at program exit
    
    int order = 1;          // total polynomial degree of basis functions
    int maxRefinement = 2;  // maximum (uniform) refinement levels
    const char *problemType = "T";
    const char *meshFile =  "../../meshes/beam-tet.mesh";
    const char *solutionName = "sincos";
    bool useRegularization = true;
    double alpha = 1.0;
    double beta  = -1.0;
    double gamma = 1.0;
    
    mfem::OptionsParser args (argc, argv);
    args.AddOption(&meshFile, "-m", "--mesh",
                   "Mesh file to use.");
    args.AddOption(&order, "-o", "--order",
                   "Finite element order (polynomial degree)");
    args.AddOption(&maxRefinement, "-r", "--refine",
                   "Max. number of (uniform) refinement steps");
    args.AddOption(&problemType, "-p", "--problem",
                   "Boundary value problem type, either (T) or (R)");
    args.AddOption(&solutionName, "-s", "--solution",
                   "Name of manufactured solution: linear, quadratic, ...");
    args.AddOption(&useRegularization, "-reg", "--regularize",
                   "-ureg", "--unregularize",
                   "Whether or not to use regularization terms to ensure "
                   "positivity of underlying Friedrichs' system");
    args.AddOption(&alpha, "-a", "--alpha",
                   "Parameter alpha in boundary face fields");
    args.AddOption(&beta, "-b", "--beta",
                   "Parameter beta in boundary face fields");
    args.AddOption(&gamma, "-c", "--gamma",
                   "Parameter gamma in boundary face fields");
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
       if (alpha <= 0.0 || beta >= 0.0 || gamma <= 0.0)
       {
           std::cerr << "Warning: Theory assumes alpha > 0, beta < 0 "
                     << "and gamma > 0\n";
       }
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
    
    // Read (coarse) mesh from file
    mfem::Mesh mesh (meshFile, 1, 1);
    mfem::ParMesh pmesh (MPI_COMM_WORLD, mesh);
    mesh.Clear();
    
    // Calculate mesh diameter on coarsest mesh
    double h_min = 0.0, h_max = 0.0, kappa_min = 0.0, kappa_max = 0.0;
    pmesh.GetCharacteristics(h_min, h_max, kappa_min, kappa_max);
        
    const double rtol = 1e-10;
    const double atol = 1e-12;
    const int maxIter = 5000;
    // Carry out convergence study to estimate (algebraic) convergence rate
    const int dim = pmesh.Dimension();
    
    mfem::Array<double> L2Errors; L2Errors.Reserve(maxRefinement + 1);
    mfem::Array<double> L2Rates; L2Rates.Reserve(maxRefinement + 1);
    mfem::Array<int> ndofs; ndofs.Reserve(maxRefinement + 1);
    mfem::Array<double> meshDiams; meshDiams.Reserve(maxRefinement + 1);
    for (int i = 0; i <= maxRefinement; ++i)
    {
        if (i > 0)
        {
            pmesh.UniformRefinement();
            h_max *= 0.5;  // halve mesh diameter
        }
        // Compute mesh statistics
        meshDiams.Append(h_max);
        
        DGDirac *dirac = nullptr;
        auto *manufactured = DiracFactory<DiracSolution>::createInstance(solutionNameStr);
        if (isProblemT)
        {
            dirac = new DGDiracT(&pmesh, manufactured, order, 
                useRegularization, alpha, beta, gamma);
        }
        else  // isProblemR == true
        {
            dirac = new DGDiracR(&pmesh, manufactured, order, 
                useRegularization, alpha, beta, gamma);
        }
        mfem::ParGridFunction solution = dirac->solve(rtol, atol, maxIter);
        const double L2Err = dirac->computeL2Error(solution);
        
        // Note: Need global vector size (across all processors)
        ndofs.Append(solution.ParFESpace()->GlobalTrueVSize());
        L2Errors.Append(L2Err);
        // Adapted from mfem/fem/convergence.cpp:
        // Compute the rate of convergence by:
        // rate = log(||u - u_h|| / ||u - u_{h/2}||)/(1/dim * log(N_{h/2}/N_{h}))
        // Note: Could alternatively estimate rate as
        // rate = log_2(||u - u_h|| / ||u - u_{h/2}||)
        double L2Rate = 0.0;
        if (i > 0)
        {
            const double num = std::log(L2Errors[i-1] / L2Err);
            const double den = std::log(static_cast<double>(ndofs[i]) / ndofs[i-1]);
            L2Rate = dim * num / den;
        }
        L2Rates.Append(L2Rate);
        
        // Cleanup
        delete dirac;
    }
    
    // Write results to output file
    if (mfem::Mpi::Root())
    {
        std::string meshName (meshFile);
        const std::size_t lastSlash = meshName.rfind('/');
        const std::size_t lastDot   = meshName.rfind('.');
        meshName = meshName.substr(lastSlash + 1, lastDot - lastSlash - 1);
        
        const std::string filename ("../out/parameters/"
            + meshName
            + ((useRegularization) ? "_reg_" : "_ureg_")
            + solutionNameStr
            + "_P" + std::to_string(order)
            + "_" + problemType 
            + ".out"
        );
        
        std::ofstream file (filename);
        if (!file)
        {
            throw std::runtime_error("Failed to open output file");
        }
        
        // Write used options to file also
        args.PrintOptions(file);
        file << "Expected convergence rate: " << (order + 0.5) << '\n';
        file << std::left << std::setw(21) << "L2 Error" 
             << std::setw(15) << " L2 Rate "
             << std::setw(11) << " NDOFs "
             << std::setw(21) << " mesh diameter h_max\n";
        for (int i = 0; i <= maxRefinement; ++i)
        {
            file << std::setw(21) << std::scientific << L2Errors[i]
                 << std::setw(15) << std::fixed << L2Rates[i]
                 << std::setw(11) << ndofs[i]
                 << std::setw(21) << std::scientific << meshDiams[i]
                 << '\n';
        }
    }
    
    return 0;
}
