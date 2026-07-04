#include "mfem.hpp"

#include "dirac.hpp"
#include "boundary_data.hpp"

int main(int argc, char **argv)
{
    // Initialize MPI and HYPRE
    mfem::Mpi::Init(argc, argv);
    mfem::Hypre::Init();
        
    int order = 1;
    int refinementLevels = 2;
    const char *meshFile = "../../meshes/sphere.vtk";
    const char *problemType = "T";
    const char *boundaryDataName = "thomogeneous";
    bool useRegularization = true;
    
    mfem::OptionsParser args (argc, argv);
    args.AddOption(&meshFile, "-m", "--mesh",
                   "Mesh file to use.");
    args.AddOption(&order, "-o", "--order",
                   "Finite element order (polynomial degree)");
    args.AddOption(&refinementLevels, "-r", "--refine",
                   "Number of (uniform) refinement steps");
    args.AddOption(&problemType, "-p", "--problem",
                   "Boundary value problem type, either (T) or (R)");
    args.AddOption(&boundaryDataName, "-b", "--boundary",
                   "Name of boundary data: thomogeneous, ...");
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
    
    const std::string boundaryDataNameStr (boundaryDataName);
    // Check if given boundary data has been registered
    if (isProblemT)
    {
        if (!DiracFactory<DiracDataT>::checkRegistered(boundaryDataNameStr))
        {
            if (mfem::Mpi::Root())
            {
                std::cerr << "Error: boundary data with name " << boundaryDataNameStr
                        << " either does not exist, or has not been registered\n";
                DiracFactory<DiracDataT>::printRegisteredClasses(std::cerr);
            }
            return 1;
        }
    }
    else  // isProblemR == true
    {
        if (!DiracFactory<DiracDataR>::checkRegistered(boundaryDataNameStr))
        {
            if (mfem::Mpi::Root())
            {
                std::cerr << "Error: boundary data with name " << boundaryDataNameStr
                        << " either does not exist, or has not been registered\n";
                DiracFactory<DiracDataR>::printRegisteredClasses(std::cerr);
            }
            return 1;
        }
    }
    
    mfem::Mesh mesh (meshFile, 1, 1);
    mfem::ParMesh pmesh (MPI_COMM_WORLD, mesh);
    mesh.Clear();
    // Refine mesh uniformly in parallel
    for (int i = 0; i < refinementLevels; ++i)
    {
        pmesh.UniformRefinement();
    }
    
    DGDirac *dirac = nullptr;
    if (isProblemT)
    {
        auto *boundary = DiracFactory<DiracDataT>::createInstance(boundaryDataNameStr);
        dirac = new DGDiracT(&pmesh, boundary, order, useRegularization);
    }
    else  // isProblemR == true
    {
        auto *boundary = DiracFactory<DiracDataR>::createInstance(boundaryDataNameStr);
        dirac = new DGDiracR(&pmesh, boundary, order, useRegularization);
    }
    
    const double rtol = 1e-12;
    const double atol = 1e-24;
    const int maxIter = 5000;
    const double start = MPI::Wtime();
    mfem::ParGridFunction solution = dirac->solve(rtol, atol, maxIter);
    const double end = MPI::Wtime();
    
    if (mfem::Mpi::Root())
    {
        std::cout << "Elapsed: " << (end - start) << " s\n";
    }
    // Save solution to file
    solution.Save("solution.gf", 8);
    pmesh.Save("refined.mesh", 8);
    
    // Cleanup
    delete dirac;
    
    return 0;
}
