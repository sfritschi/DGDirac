#include "mfem.hpp"

#include <iostream>
#include <cassert>

double maxDiscrepancyElemMat(mfem::BilinearForm *a)
{
    double maxError = 0.0;
    const auto fes = a->FESpace();
    const auto mesh = fes->GetMesh();
    
    const int nElems = fes->GetNE();
    const int dim = mesh->Dimension();
    
    assert(dim == 3);
    
    // Manually compute element matrix
    mfem::DenseMatrix bgrad (dim, dim+1);
    // Set basis function gradients matrix
    const double grad1[] = {-1.0, -1.0, -1.0};
    const double grad2[] = {1.0, 0.0, 0.0};
    const double grad3[] = {0.0, 1.0, 0.0};
    const double grad4[] = {0.0, 0.0, 1.0};
    
    bgrad.SetCol(0, grad1);
    bgrad.SetCol(1, grad2);
    bgrad.SetCol(2, grad3);
    bgrad.SetCol(3, grad4);
    
    const mfem::DenseMatrix bgradT (bgrad, 'T');
    
    mfem::DenseMatrix elmat, pointmat;
    for (int i = 0; i < nElems; ++i) {
        a->ComputeElementMatrix(i, elmat);
        mesh->GetPointMatrix(i, pointmat);
        
        mfem::Vector p1;
        pointmat.GetColumn(0, p1);
        
        mfem::DenseMatrix jac (dim, dim);
        for (int j = 0; j < jac.NumCols(); ++j) {
            mfem::Vector pj, jcol (dim);
            pointmat.GetColumn(j+1, pj);
            // Note: subtract does NOT set the size of output Vector, while GetColumn does...
            subtract(pj, p1, jcol);
            jac.SetCol(j, jcol);
        }
        // Compute scale factor for applied transformation
        const double scaleFactor = std::fabs(jac.Det()) / 6.0;
        
        assert(pointmat.NumCols() == dim + 1 && "Mismatch in expected dim.");
    
        mfem::DenseMatrix jacT (jac, 'T');  // construct as transpose
        mfem::DenseMatrix M (jac.NumRows(), jac.NumCols());
        mfem::Mult(jacT, jac, M);
        // Invert M matrix
        M.Invert();
        
        mfem::DenseMatrix K (elmat.NumRows(), elmat.NumCols());
        mfem::DenseMatrix temp (dim, dim + 1);
        mfem::Mult(M, bgrad, temp);
        mfem::Mult(bgradT, temp, K);
        
        K *= scaleFactor;
        
        // Subtract (ground truth) element matrix from K
        K -= elmat;
        // Compute maximum norm error
        const double error = K.MaxMaxNorm();
        // Update maxError
        if (error > maxError) maxError = error;
    }
    
    return maxError;
}

int main(int argc, char **argv)
{
    // Initialize MPI environment (Finalize is called automatically on destruction)
    //mfem::Mpi::Init();
    //mfem::Hypre::Init();
    
    std::cout << mfem::GetVersionStr() << '\n';
    
    // Read mesh from file (serial) (generate_edges = refine = 1)
    mfem::Mesh mesh ("../../meshes/escher.mesh", 1, 1);
    const auto meshElems = mesh.GetElementsArray();
    const int nElems = mesh.GetNE();
    std::cout << "#Elements: " << nElems << '\n';
    
    // Iterate over elements of mesh (expected to be tetrahedra)
    for (int i = 0; i < nElems; ++i) {
        if (meshElems[i]->GetType() != mfem::Element::Type::TETRAHEDRON) {
            std::cerr << "Not all elements are tetrahedra. Exiting...\n";
            return -1;
        }
        
        std::cout << "Elem: " << i << " Vertices: ";
        // Print list of vertices (indices) of given element
        mfem::Array<int> vertices;
        meshElems[i]->GetVertices(vertices);
        for (const auto vertex : vertices) {
            std::cout << vertex << ' ';
        }
        std::cout << '\n';
    }
    
    const int dim   = mesh.Dimension();
    const int order = 1;
    const mfem::FiniteElementCollection *fec = new mfem::H1_FECollection(order, dim);
    mfem::FiniteElementSpace *fes = new mfem::FiniteElementSpace(&mesh, fec);
    
    mfem::BilinearForm *a = new mfem::BilinearForm(fes);
    mfem::ConstantCoefficient one (1.0);
    a->AddDomainIntegrator(new mfem::DiffusionIntegrator(one));
    
    // MFEM uses column-major storage
    //for (int j = 0; j < elmat.NumCols(); ++j) {
    //    for (int i = 0; i < elmat.NumRows(); ++i) {
    //        std::cout << elmat(i, j) << ' ';
    //    }
    //    std::cout << '\n';
    //}
    //std::cout << "\nPoints (coordinates) of Elem 0:\n";
    //pointmat.Print();
    //std::cout << '\n';
    //std::cout << "Element Matrix for (grad u, grad v) of Elem 0:\n";
    //elmat.Print();
    
    const double maxError = maxDiscrepancyElemMat(a);
    std::printf("Max. Error in Elem. Matrix: %.8e\n", maxError);
    
    delete fec;
    delete fes;
    delete a;
    
    return 0;
}
