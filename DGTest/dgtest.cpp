#include "mfem.hpp"

#include <iostream>
#include <cassert>

int main(void)
{
    // Read tetrahedral mesh
    mfem::Mesh *mesh = new mfem::Mesh("../../meshes/beam-tet.mesh", 1, 1);
    
    const int dim   = mesh->Dimension();
    const int order = 1;  // polynomial degree of FEs
    const mfem::FiniteElementCollection *fec = new mfem::DG_FECollection(order, dim);
    
    std::cout << "FECollection Name: " << fec->Name() << '\n';
    // Continuity type
    std::cout << "Continuity: ";
    switch (fec->GetContType()) {
        case mfem::FiniteElementCollection::CONTINUOUS:
            std::cout << "CONTINUOUS\n";
            break;
        case mfem::FiniteElementCollection::TANGENTIAL:
            std::cout << "TANGENTIAL\n";
            break;
        case mfem::FiniteElementCollection::NORMAL:
            std::cout << "NORMAL\n";
            break;
        default:
            std::cout << "DISCONTINUOUS\n";
    }
    
    const int vectorDim = 3;
    mfem::FiniteElementSpace *fes = new mfem::FiniteElementSpace(mesh, fec, vectorDim);
    std::cout << "Vector dim.: " << fes->GetVDim() << '\n';
    if (fes->IsDGSpace()) {
        std::cout << "discontinuous Galerkin space (L2)\n";
    }
    
    const int elemIdx = 0;
    if (mesh->GetNE() > elemIdx) {
        // Get points associated with element
        //mfem::DenseMatrix pointMat;
        //mesh.GetPointMatrix(elemIdx, pointMat);
        //mfem::Vector col;
        //pointMat.GetColumn(0, col);
        // Compute diameter of element
        const double h_max = mesh->GetElementSize(elemIdx, 2);
        std::cout << "Diam.: " << h_max << '\n';
        std::cout << "Elem. Volume: " << mesh->GetElementVolume(elemIdx) << '\n';
        
        const mfem::FiniteElement *fe = fes->GetFE(elemIdx);
        std::cout << "FE DOFs: " << fe->GetDof() << '\n';
        std::cout << "FE Vector dim.: " << fe->GetVDim() << '\n';
        std::cout << "FE Curl dim.: " << fe->GetCurlDim() << '\n';
        
        // Evaluate shape functions at integration point
        mfem::IntegrationPoint ip;
        //ip.Set3(col.GetData());
        ip.Set3(1./4., 1./8., 1./2.);

        mfem::Vector shape;
        // Note: IntegrationPoint ip assumed to be in reference space
        fe->CalcShape(ip, shape);
        
        std::cout << "Shape function vector:\n";
        shape.Print();
        
        // Evaluate gradients of shape functions at ip
        mfem::DenseMatrix dshape;
        fe->CalcDShape(ip, dshape);
        
        std::cout << "Shape function gradients:\n";
        dshape.Print();
    } else {
        std::cerr << "Element not found. Exiting...\n";
    }
    
    // Cleanup
    delete fes;
    delete fec;
    delete mesh;
    
    return 0;
}
