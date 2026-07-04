#include "mfem.hpp"

#include "bilinteg_custom.hpp"
#include "lininteg_custom.hpp"
#include "coefficient_custom.hpp"

#include <limits>  // double precision machine epsilon

#include <gtest/gtest.h>

// Absolute error tolerance
const double errtol = std::numeric_limits<double>::epsilon();

// Forward declarations --> see end of file for definition
void F_coef(const mfem::Vector &x, mfem::Vector &v);
double f_coef(const mfem::Vector &x);

void checkElmat(const mfem::DenseMatrix &elmat, const mfem::DenseMatrix &expected)
{
    ASSERT_EQ (elmat.Height(), expected.Height()) << "wrong number of rows";
    ASSERT_EQ (elmat.Width(), expected.Width()) << "wrong number of columns";
    
    for (int j = 0; j < elmat.Width(); ++j)
    {
        for (int i = 0; i < elmat.Height(); ++i)
        {
            EXPECT_NEAR (expected(i, j), elmat(i, j), errtol)
                << "elmat differs at (i = " << i << ", j = " << j << ")";
        }
    }
}

void checkElvect(const mfem::Vector &elvect, const mfem::Vector &expected)
{
    ASSERT_EQ (elvect.Size(), expected.Size()) << "wrong size";
    
    for (int i = 0; i < elvect.Size(); ++i)
    {
        EXPECT_NEAR (expected(i), elvect(i), errtol) 
            << "elvect differs for i = " << i;
    }
}

TEST (VectorCurlIntegrator, elmat)
{
    const double a = 1.0 / 24.0;
    const mfem::DenseMatrix expected ({
        {0, 0, 0, 0, a, 0, 0, -a, -a, 0, a, 0},
        {0, 0, 0, 0, a, 0, 0, -a, -a, 0, a, 0},
        {0, 0, 0, 0, a, 0, 0, -a, -a, 0, a, 0},
        {0, 0, 0, 0, a, 0, 0, -a, -a, 0, a, 0},
        {-a, 0, 0, a, 0, 0, 0, 0, a, -a, 0, 0},
        {-a, 0, 0, a, 0, 0, 0, 0, a, -a, 0, 0},
        {-a, 0, 0, a, 0, 0, 0, 0, a, -a, 0, 0},
        {-a, 0, 0, a, 0, 0, 0, 0, a, -a, 0, 0},
        {a, 0, -a, 0, -a, a, 0, 0, 0, 0, 0, 0},
        {a, 0, -a, 0, -a, a, 0, 0, 0, 0, 0, 0},
        {a, 0, -a, 0, -a, a, 0, 0, 0, 0, 0, 0},
        {a, 0, -a, 0, -a, a, 0, 0, 0, 0, 0, 0}
    });
    
    mfem::Mesh mesh ("../../meshes/ref-tet.mesh", 1, 0);
    
    const int p = 1;                   // total polynomial degree
    const int dim = mesh.Dimension();  // spatial dimension of mesh (3D)
    
    mfem::H1_FECollection h1 (p, dim);
    mfem::FiniteElementSpace fes (&mesh, &h1, 3);  // (3D) scalar FE
    
    const mfem::FiniteElement &fe = *fes.GetFE(0);
    auto &eltrans = *fes.GetElementTransformation(0);
    
    mfem::ConstantCoefficient one (1.0);
    dgdirac::VectorCurlIntegrator vc (one);
    
    mfem::DenseMatrix elmat;
    vc.AssembleElementMatrix(fe, eltrans, elmat);
    
    checkElmat(elmat, expected);
}

TEST (BoundaryDotDotIntegrator, elmat)
{
    const double a = 1.0 / (12.0 * std::sqrt(3.0));
    const double b = 0.5 * a;
    const mfem::DenseMatrix expected ({
        {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {0, a, b, b, 0, a, b, b, 0, a, b, b},
        {0, b, a, b, 0, b, a, b, 0, b, a, b},
        {0, b, b, a, 0, b, b, a, 0, b, b, a},
        {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {0, a, b, b, 0, a, b, b, 0, a, b, b},
        {0, b, a, b, 0, b, a, b, 0, b, a, b},
        {0, b, b, a, 0, b, b, a, 0, b, b, a},
        {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {0, a, b, b, 0, a, b, b, 0, a, b, b},
        {0, b, a, b, 0, b, a, b, 0, b, a, b},
        {0, b, b, a, 0, b, b, a, 0, b, b, a}
    });
    
    mfem::Mesh mesh ("../../meshes/ref-tet.mesh", 1, 0);
    
    const int p = 1;                   // total polynomial degree
    const int dim = mesh.Dimension();  // spatial dimension of mesh (3D)
    
    mfem::H1_FECollection fec (p, dim);
    mfem::FiniteElementSpace fes (&mesh, &fec, 3);  // (3D) scalar FE
    
    const mfem::FiniteElement &be = *fes.GetFE(0);
    // Note: Face 0 is diagonal face of reference element with 
    // normal direction = (1, 1, 1)
    auto &facetrans = *mesh.GetFaceElementTransformations(0);
    
    mfem::ConstantCoefficient one (1.0);
    dgdirac::BoundaryDotDotIntegrator bdr (one);
    
    mfem::DenseMatrix elmat;
    bdr.AssembleFaceMatrix(be, be, facetrans, elmat);
    
    checkElmat(elmat, expected);
}

TEST (BoundaryDotIntegrator, elmat)
{
    const double a = 1.0 / 12.0;
    const double b = 0.5 * a;
    const mfem::DenseMatrix expected ({
        {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {0, a, b, b, 0, a, b, b, 0, a, b, b},
        {0, b, a, b, 0, b, a, b, 0, b, a, b},
        {0, b, b, a, 0, b, b, a, 0, b, b, a}
    });
    
    mfem::Mesh mesh ("../../meshes/ref-tet.mesh", 1, 0);
    
    const int p = 1;                   // total polynomial degree
    const int dim = mesh.Dimension();  // spatial dimension of mesh (3D)
    
    mfem::H1_FECollection fec (p, dim);
    mfem::FiniteElementSpace fes (&mesh, &fec, 3);  // (3D) scalar FE
    
    const mfem::FiniteElement &be = *fes.GetFE(0);
    // Note: Face 0 is diagonal face of reference element with 
    // normal direction = (1, 1, 1)
    auto &facetrans = *mesh.GetFaceElementTransformations(0);
    
    const int ndof = be.GetDof();
    mfem::DenseMatrix elmat (ndof, dim * ndof);
    elmat = 0.0;
    
    mfem::Vector ek (dim);
    for (int i = 0; i < dim; ++i)
    {
        ek = 0.0;
        ek(i) = 1.0;
        
        mfem::VectorConstantCoefficient u (ek);
        dgdirac::BoundaryDotIntegrator bdr (u);
        mfem::DenseMatrix elmat_comp;
        bdr.AssembleFaceMatrix(be, be, facetrans, elmat_comp);
        elmat.AddSubMatrix(0, i * ndof, elmat_comp);
    }
    
    checkElmat(elmat, expected);
}

TEST (BoundaryCrossCrossIntegrator, elmat)
{
    const double a = 1.0 / (12.0 * std::sqrt(3.0));
    const double b = 0.5 * a;
    const double a2 = 2.0 * a;
    const double b2 = 2.0 * b;
    const mfem::DenseMatrix expected ({
        {0, 0,  0,  0,  0, 0,  0,  0,  0, 0,  0,  0},
        {0, a2, b2, b2, 0, -a, -b, -b, 0, -a, -b, -b},
        {0, b2, a2, b2, 0, -b, -a, -b, 0, -b, -a, -b},
        {0, b2, b2, a2, 0, -b, -b, -a, 0, -b, -b, -a},
        {0, 0,  0,  0,  0, 0,  0,  0,  0, 0,  0,  0},
        {0, -a, -b, -b, 0, a2, b2, b2, 0, -a, -b, -b},
        {0, -b, -a, -b, 0, b2, a2, b2, 0, -b, -a, -b},
        {0, -b, -b, -a, 0, b2, b2, a2, 0, -b, -b, -a},
        {0, 0,  0,  0,  0, 0,  0,  0,  0, 0,  0,  0},
        {0, -a, -b, -b, 0, -a, -b, -b, 0, a2, b2, b2},
        {0, -b, -a, -b, 0, -b, -a, -b, 0, b2, a2, b2},
        {0, -b, -b, -a, 0, -b, -b, -a, 0, b2, b2, a2}
    });
    
    mfem::Mesh mesh ("../../meshes/ref-tet.mesh", 1, 0);
    
    const int p = 1;                   // total polynomial degree
    const int dim = mesh.Dimension();  // spatial dimension of mesh (3D)
    
    mfem::H1_FECollection fec (p, dim);
    mfem::FiniteElementSpace fes (&mesh, &fec, 3);  // (3D) scalar FE
    
    const mfem::FiniteElement &be = *fes.GetFE(0);
    // Note: Face 0 is diagonal face of reference element with 
    // normal direction = (1, 1, 1)
    auto &facetrans = *mesh.GetFaceElementTransformations(0);
    
    mfem::ConstantCoefficient one (1.0);
    dgdirac::BoundaryCrossCrossIntegrator bdr (one);
    
    mfem::DenseMatrix elmat;
    bdr.AssembleFaceMatrix(be, be, facetrans, elmat);
    
    checkElmat(elmat, expected);
}

TEST (BoundaryCrossIntegrator, elmat)
{
    const double a = 1.0 / 12.0;
    const double b = 0.5 * a;
    const mfem::DenseMatrix expected ({
        {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, a, b, b, 0, -a, -b, -b},
        {0, 0, 0, 0, 0, b, a, b, 0, -b, -a, -b},
        {0, 0, 0, 0, 0, b, b, a, 0, -b, -b, -a},
        {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {0, -a, -b, -b, 0, 0, 0, 0, 0, a, b, b},
        {0, -b, -a, -b, 0, 0, 0, 0, 0, b, a, b},
        {0, -b, -b, -a, 0, 0, 0, 0, 0, b, b, a},
        {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {0, a, b, b, 0, -a, -b, -b, 0, 0, 0, 0},
        {0, b, a, b, 0, -b, -a, -b, 0, 0, 0, 0},
        {0, b, b, a, 0, -b, -b, -a, 0, 0, 0, 0}
    });
    
    mfem::Mesh mesh ("../../meshes/ref-tet.mesh", 1, 0);
    
    const int p = 1;                   // total polynomial degree
    const int dim = mesh.Dimension();  // spatial dimension of mesh (3D)
    
    mfem::H1_FECollection fec (p, dim);
    mfem::FiniteElementSpace fes (&mesh, &fec, 3);  // (3D) scalar FE
    
    const mfem::FiniteElement &be = *fes.GetFE(0);
    // Note: Face 0 is diagonal face of reference element with 
    // normal direction = (1, 1, 1)
    auto &facetrans = *mesh.GetFaceElementTransformations(0);
    
    mfem::ConstantCoefficient one (1.0);
    dgdirac::BoundaryCrossIntegrator bdr (one);
    
    mfem::DenseMatrix elmat;
    bdr.AssembleFaceMatrix(be, be, facetrans, elmat);
    
    checkElmat(elmat, expected);
}

TEST (DGTraceDiffIntegrator, elmat1D)
{
    mfem::Mesh mesh ("../../meshes/interior.mesh", 1, 0);
    
    const int p = 1;                   // total polynomial degree
    const int dim = mesh.Dimension();  // spatial dimension of mesh (3D)
    
    mfem::DG_FECollection fec (p, dim);
    mfem::FiniteElementSpace fes (&mesh, &fec, 1);  // (1D) scalar FE
    
    // Note: Face 0 is diagonal face of reference element with 
    // normal direction = (1, 1, 1)
    auto &facetrans = *mesh.GetInteriorFaceTransformations(0);
    const auto &el1 = *fes.GetFE(facetrans.Elem1No);
    const auto &el2 = *fes.GetFE(facetrans.Elem2No);
    
    // Use DGTraceIntegrator to compute the element matrix for
    // ([u], [v]), which is the same as for DGTraceDiffIntegrator
    mfem::DenseMatrix expected;
    // Note: Normal vector to (interior) face
    // is 1 / sqrt(3) * (1, 1, 1)
    const double a = 1.0 / std::sqrt(3.0);
    const mfem::Vector v ({a, a, a});
    mfem::VectorConstantCoefficient u (v);
    mfem::DGTraceIntegrator dg (u, 0.0, 1.0);
    dg.AssembleFaceMatrix(el1, el2, facetrans, expected);
    
    mfem::DenseMatrix elmat;
    dgdirac::DGTraceDiffIntegrator dgdiff (fes.GetVDim());
    dgdiff.AssembleFaceMatrix(el1, el2, facetrans, elmat);
    
    checkElmat(elmat, expected);
}

TEST (DGTraceDiffIntegrator, elmat3D)
{
    mfem::Mesh mesh ("../../meshes/interior.mesh", 1, 0);
    
    const int p = 1;                   // total polynomial degree
    const int dim = mesh.Dimension();  // spatial dimension of mesh (3D)
    
    mfem::DG_FECollection fec (p, dim);
    mfem::FiniteElementSpace fes (&mesh, &fec, 3);  // (3D) vector FE
    
    // Note: Face 0 is diagonal face of reference element with 
    // normal direction = (1, 1, 1)
    auto &facetrans = *mesh.GetInteriorFaceTransformations(0);
    const auto &el1 = *fes.GetFE(facetrans.Elem1No);
    const auto &el2 = *fes.GetFE(facetrans.Elem2No);
    
    // Use DGTraceIntegrator to compute the element matrix for
    // ([u], [v]), which is the same as for DGTraceDiffIntegrator
    const int nd = el1.GetDof();
    mfem::DenseMatrix expected (dim * nd * 2);
    expected = 0.0;
    // Note: Normal vector to (interior) face
    // is 1 / sqrt(3) * (1, 1, 1)
    mfem::DenseMatrix elmat1D;
    // Compute expected elmat for 1D case
    const double a = 1.0 / std::sqrt(3.0);
    const mfem::Vector v ({a, a, a});
    mfem::VectorConstantCoefficient u (v);
    mfem::DGTraceIntegrator dg (u, 0.0, 1.0);
    dg.AssembleFaceMatrix(el1, el2, facetrans, elmat1D);
    // Construct expected elmat for 3D case from 1D matrix
    for (int i = 0; i < 2; ++i)
    {
        const int ibeg = i * nd * dim;
        for (int j = 0; j < 2; ++j)
        {
            const int jbeg = j * nd * dim;
            mfem::DenseMatrix elmat1DBlock;
            elmat1D.GetSubMatrix(i * nd, (i + 1) * nd, 
                                 j * nd, (j + 1) * nd, elmat1DBlock);
            for (int k = 0; k < dim; ++k)
            {
                const int kbeg = k * nd;
                expected.AddSubMatrix(ibeg + kbeg, 
                                      jbeg + kbeg, elmat1DBlock);
            }
        }
    }
    
    mfem::DenseMatrix elmat;
    dgdirac::DGTraceDiffIntegrator dgdiff (fes.GetVDim());
    dgdiff.AssembleFaceMatrix(el1, el2, facetrans, elmat);
    
    checkElmat(elmat, expected);
}

TEST (DGTraceCrossIntegrator, elmat3D)
{
    mfem::Mesh mesh ("../../meshes/interior.mesh", 1, 0);
    
    const int p = 1;                   // total polynomial degree
    const int dim = mesh.Dimension();  // spatial dimension of mesh (3D)
    
    mfem::DG_FECollection fec (p, dim);
    mfem::FiniteElementSpace fes (&mesh, &fec, 3);  // (3D) vector FE
    
    // Note: Face 0 is diagonal face of reference element with 
    // normal direction = (1, 1, 1)
    auto &facetrans = *mesh.GetInteriorFaceTransformations(0);
    const auto &el1 = *fes.GetFE(facetrans.Elem1No);
    const auto &el2 = *fes.GetFE(facetrans.Elem2No);
    
    // Use DGTraceIntegrator to compute the element matrix for
    // ([u], [v]), which is the same as for DGTraceDiffIntegrator
    const int nd = el1.GetDof();
    mfem::DenseMatrix expected (dim * nd * 2);
    expected = 0.0;
    // Note: Normal vector to (interior) face
    // is 1 / sqrt(3) * (1, 1, 1)
    mfem::DenseMatrix elmat1D;
    // Compute expected elmat for 1D case
    const double a = 1.0 / std::sqrt(3.0);
    const mfem::Vector v ({a, a, a});
    mfem::VectorConstantCoefficient u (v);
    mfem::DGTraceIntegrator dg (u, 1.0, 0.0);
    dg.AssembleFaceMatrix(el1, el2, facetrans, elmat1D);
    elmat1D.Transpose();  // change elmat from ({u}, [v]) to ([u], {v})
    
    // Compute matrix of cross product with normal [n]_x
    const mfem::DenseMatrix cross ({
        {0, a, -a},
        {-a, 0, a},
        {a, -a, 0}
    });
    // Construct expected elmat for 3D case from 1D matrix
    for (int i = 0; i < 2; ++i)
    {
        const int ibeg = i * nd * dim;
        for (int j = 0; j < 2; ++j)
        {
            const int jbeg = j * nd * dim;
            mfem::DenseMatrix elmat1DBlock;
            elmat1D.GetSubMatrix(i * nd, (i + 1) * nd, 
                                 j * nd, (j + 1) * nd, elmat1DBlock);
            for (int k = 0; k < dim; ++k)
            {
                const int kbeg = k * nd;
                for (int l = 0; l < dim; ++l)
                {
                    if (l == k) continue;  // 0 on diagonal
                    
                    // Scale the current block with component
                    mfem::DenseMatrix elmat1DBlockScaled = elmat1DBlock;
                    elmat1DBlockScaled *= cross(k, l);
                    
                    const int lbeg = l * nd;
                    expected.AddSubMatrix(ibeg + kbeg, 
                                          jbeg + lbeg, elmat1DBlockScaled);
                }
            }
        }
    }
    
    mfem::DenseMatrix elmat;
    dgdirac::DGTraceCrossIntegrator dgcross;
    dgcross.AssembleFaceMatrix(el1, el2, facetrans, elmat);
        
    checkElmat(elmat, expected);
}

TEST (VectorBoundaryTangentLFIntegrator, elvect)
{
    const double a = 1.0 / 24.0;
    const mfem::Vector expected ({
        0.0,
        -a,
        0.0,
        a,
        0.0,
        0.0,
        a,
        -a,
        0.0,
        a,
        -a,
        0.0
    });
    
    mfem::Mesh mesh ("../../meshes/ref-tet.mesh", 1, 0);
    
    const int p = 1;                   // total polynomial degree
    const int dim = mesh.Dimension();  // spatial dimension of mesh (3D)
    
    mfem::H1_FECollection fec (p, dim);
    mfem::FiniteElementSpace fes (&mesh, &fec, 3);  // (3D) scalar FE
    
    const mfem::FiniteElement &be = *fes.GetFE(0);
    // Note: Face 0 is diagonal face of reference element with 
    // normal direction = (1, 1, 1)
    auto &facetrans = *mesh.GetFaceElementTransformations(0);
    
    mfem::VectorFunctionCoefficient F (dim, F_coef);
    dgdirac::VectorBoundaryTangentLFIntegrator lfi (F);
    mfem::Vector elvect;
    lfi.AssembleRHSElementVect(be, facetrans, elvect);
    
    checkElvect(elvect, expected);
}

TEST (VectorBoundaryCustomFluxLFIntegrator, elvect)
{
    const double a = 1.0 / 24.0;
    const double b = 2.0 * a;
    const mfem::Vector expected ({
        0.0,
        a,
        b,
        a,
        0.0,
        a,
        b,
        a,
        0.0,
        a,
        b,
        a
    });
    
    mfem::Mesh mesh ("../../meshes/ref-tet.mesh", 1, 0);
    
    const int p = 1;                   // total polynomial degree
    const int dim = mesh.Dimension();  // spatial dimension of mesh (3D)
    
    mfem::H1_FECollection fec (p, dim);
    mfem::FiniteElementSpace fes (&mesh, &fec, 3);  // (3D) scalar FE
    
    const mfem::FiniteElement &be = *fes.GetFE(0);
    // Note: Face 0 is diagonal face of reference element with 
    // normal direction = (1, 1, 1)
    auto &facetrans = *mesh.GetFaceElementTransformations(0);
    
    mfem::FunctionCoefficient f (f_coef);
    dgdirac::VectorBoundaryCustomFluxLFIntegrator lfi (f);
    mfem::Vector elvect;
    lfi.AssembleRHSElementVect(be, facetrans, elvect);
    
    checkElvect(elvect, expected);
}

TEST (NormalTraceFunctionCoefficient, coef)
{
    mfem::Mesh mesh ("../../meshes/ref-tet.mesh", 1, 0);
    
    // Note: (Boundary) face 0 is diagonal face of reference element with 
    // normal direction = (1, 1, 1)
    const int dim = 3;
    const double a = 1.0 / std::sqrt(3.0);
    const mfem::Vector normal ({a, a, a});
    auto &facetrans = *mesh.GetFaceElementTransformations(0);
    
    ASSERT_EQ (facetrans.GetSpaceDim(), dim) << "Wrong spatial dimension";
    
    const int order = 6;  // arbitrary
    const mfem::IntegrationRule *ir = &mfem::IntRules.Get(
        facetrans.GetGeometryType(), order
    );
    
    dgdirac::NormalTraceFunctionCoefficient ncoef (F_coef);
    for (int i = 0; i < ir->GetNPoints(); ++i)
    {
        const mfem::IntegrationPoint &ip = ir->IntPoint(i);
        
        // Evaluate f . n directly
        mfem::Vector transip (dim);
        facetrans.Transform(ip, transip);
        
        mfem::Vector f (dim);
        F_coef(transip, f);
        
        const double expected = f * normal;
        // Evaluate f . n using NormalTraceFunctionCoefficient
        const double val = ncoef.Eval(facetrans, ip);
        
        EXPECT_NEAR (expected, val, errtol) << "coefficient values differ";
    }
}

TEST (TangentTraceFunctionCoefficient, coef)
{
    mfem::Mesh mesh ("../../meshes/ref-tet.mesh", 1, 0);
    
    // Note: (Boundary) face 0 is diagonal face of reference element with 
    // normal direction = (1, 1, 1)
    const int dim = 3;
    const double a = 1.0 / std::sqrt(3.0);
    const mfem::Vector normal ({a, a, a});
    auto &facetrans = *mesh.GetFaceElementTransformations(0);
    
    ASSERT_EQ (facetrans.GetSpaceDim(), dim) << "Wrong spatial dimension";
    
    const int order = 6;  // arbitrary
    const mfem::IntegrationRule *ir = &mfem::IntRules.Get(
        facetrans.GetGeometryType(), order
    );
    
    dgdirac::TangentTraceFunctionCoefficient tcoef (dim, F_coef);
    for (int i = 0; i < ir->GetNPoints(); ++i)
    {
        const mfem::IntegrationPoint &ip = ir->IntPoint(i);
        
        // Evaluate f x n directly
        mfem::Vector transip (dim);
        facetrans.Transform(ip, transip);
        
        mfem::Vector f (dim);
        F_coef(transip, f);
        
        const mfem::Vector expected ({
            f(1) * normal(2) - f(2) * normal(1),
            f(2) * normal(0) - f(0) * normal(2),
            f(0) * normal(1) - f(1) * normal(0)
        });
        // Evaluate f x n using TangentTraceFunctionCoefficient
        mfem::Vector val (dim);
        tcoef.Eval(val, facetrans, ip);
        
        for (int i = 0; i < dim; ++i)
        {
            EXPECT_NEAR (expected(i), val(i), errtol) 
                << "coefficient values differ for i = " << i;
        }
    }
}

int main(int argc, char **argv) 
{
    // Note: Do NOT refine mesh (reorders vertices)
    // Mesh containing single reference tetrahedron with nodes:
    // (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)
    // H1 local shape functions (p = 1):
    // U_1(r, s, t) = 1 - r - s - t
    // U_2(r, s, t) = r
    // U_3(r, s, t) = s
    // U_4(r, s, t) = t
    // DG local shape functions (p = 1):
    // U_1(r, s, t) = (4b + 1) * (1 - r - s - t) - b
    // U_2(r, s, t) = (4b + 1) * r - b
    // U_3(r, s, t) = (4b + 1) * s - b
    // U_4(r, s, t) = (4b + 1) * t - b
    // with b \approx 0.3660254037844387
    
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

void F_coef(const mfem::Vector &x, mfem::Vector &v)
{
    v(0) = x(1);  // y
    v(1) = x(0);  // x
    v(2) = x(2);  // z
}

double f_coef(const mfem::Vector &x)
{
    return x(1);  // y
}
