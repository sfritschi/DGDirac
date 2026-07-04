#include "mfem.hpp"

#include <iostream>
#include <fstream>
#include <cassert>

int main(void)
{   
    const int order    = 1;      // degree of Lagrangian Finite Elements
    const int maxElems = 10000;  // Upper bound on number of elements of refined mesh
    // Discontinuous Galerkin parameters (typical values)
    const double sigma = -1.0;
    const double kappa = std::pow(static_cast<double>(order) + 1, 2);
    
    // Initialize mesh (serially) and refine it uniformly, s.t.
    // total number of elements does not exceed maxElems
    mfem::Mesh mesh ("../../meshes/star.mesh", 1, 1);
    const int dim = mesh.Dimension();  // spatial dimension of mesh
    
    {
        // Determine necessary number of refinement steps to reach just below maxElems
        // elements
        const int refineLevels = static_cast<int>(std::floor(
            std::log2(static_cast<double>(maxElems) / mesh.GetNE()) / dim
        ));
        
        for (int i = 0; i < refineLevels; ++i) {
            mesh.UniformRefinement();
        }
    }
    
    // Declare FE collection and space -> DG_FE == L2_FE
    const mfem::FiniteElementCollection *fec = new mfem::DG_FECollection(order, dim);
    // default arg. vdim = 1 -> scalar-valued FE space
    mfem::FiniteElementSpace fes (&mesh, fec);
    
    std::cout << "FE Collection name: " << fec->Name() << '\n';
    // NDofs == 4 * NE, since quadrilateral elements of 1st order (4 unkowns per elem.)
    const int NDOFs = fes.GetNDofs();
    const int NE    = fes.GetNE();
    
    std::cout << "FE #Elems. " << NE << '\n';
    std::cout << "FE #DOFs: " << NDOFs << '\n';
    
    //for (int i = 0; i < NE; ++i) {
    //    assert(fes.GetElementType(i) == mfem::Element::Type::QUADRILATERAL);
    //}
    
    // Initialize linear form (r.h.s. == 1)
    mfem::ConstantCoefficient one (1.0);
    // Dirichlet data == 0.0
    mfem::ConstantCoefficient zero (0.0);
    
    mfem::LinearForm lf (&fes);
    lf.AddDomainIntegrator(new mfem::DomainLFIntegrator(one));
    lf.AddBdrFaceIntegrator(new mfem::DGDirichletLFIntegrator(zero, one, sigma, kappa));
    lf.Assemble();
    
    // Initialize bilinear form for negative Laplacian
    mfem::BilinearForm a (&fes);
    //a.SetAssemblyLevel(mfem::AssemblyLevel::FULL);  // unnecessary
    // Add integrators for interior of domain/boundary
    a.AddDomainIntegrator(new mfem::DiffusionIntegrator(one));
    a.AddInteriorFaceIntegrator(new mfem::DGDiffusionIntegrator(one, sigma, kappa));
    a.AddBdrFaceIntegrator(new mfem::DGDiffusionIntegrator(one, sigma, kappa));
    a.Assemble();
    a.Finalize();  // finalize matrix initialization
    
    // Retrieve (sparse) matrix of LSE
    const mfem::SparseMatrix &Amat = a.SpMat();
    
    // Prepare solution function
    mfem::GridFunction x (&fes);
    x = 0.0;  // initialize
    
    // Solve LSE iteratively (using preconditioning)
    mfem::GSSmoother M(Amat);
    // Amat: System matrix (operator)
    // M: Preconditioner (solver)
    // lf: r.h.s. (vector)
    // 1: printing interval
    // 500: max. iterations
    // 1e-12, 1e-24: relative/absolute tolerances (residual)
    mfem::PCG(Amat, M, lf, x, 1, 500, 1e-12, 1e-24);
    
    // Write solution and refined mesh to file
    mesh.Save("refined.mesh", 8);
    x.Save("sol.gf", 8);
    
    // Cleanup
    delete fec;
    
    return 0;
}
