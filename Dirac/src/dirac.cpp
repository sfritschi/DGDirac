#include "dirac.hpp"

#include "bilinteg_custom.hpp"
#include "lininteg_custom.hpp"
#include "coefficient_custom.hpp"  // only needed for manufactured solution

void DGDirac::initFES(mfem::ParMesh *pmesh)
{
    if (!pmesh || pmesh->Dimension() != dim)
    {
        throw std::runtime_error("Expected 3D mesh");
    }
    
    // Discontinuous Galerkin FE collection (same as L2)
    m_fec = std::make_unique<mfem::DG_FECollection>(m_order, dim);
    // Define finite element spaces
    m_fesScalar = std::make_unique<mfem::ParFiniteElementSpace>(pmesh, m_fec.get(), 1);
    // Note: Use ordering by nodes (innermost loop) --> default
    m_fesVector = std::make_unique<mfem::ParFiniteElementSpace>(pmesh, m_fec.get(), dim, mfem::Ordering::byNODES);
    m_fesTotal  = std::make_unique<mfem::ParFiniteElementSpace>(pmesh, m_fec.get(), totalVDim, mfem::Ordering::byNODES);
    
    // Initialize array describing offsets in solution
    // Note: Offsets (VSize) are LOCAL to individual processor
    m_offsets[0] = 0;  // start
    m_offsets[1] = m_fesScalar->GetTrueVSize();  // U_0 (1D)
    m_offsets[2] = m_fesVector->GetTrueVSize();  // U_1 (3D)
    m_offsets[3] = m_fesVector->GetTrueVSize();  // U_2 (3D)
    m_offsets[4] = m_fesScalar->GetTrueVSize();  // U_3 (1D)
    m_offsets.PartialSum();
}

DGDirac::DGDirac(mfem::ParMesh *pmesh, int order, bool useRegularization,
    double alpha, double beta, double gamma) :
    m_order(order), m_offsets(nBlocks + 1), m_useRegularization(useRegularization),
    m_alpha(alpha), m_beta(beta), m_gamma(gamma)
{
    initFES(pmesh);
}

int DGDirac::problemDimension() const
{
    return m_fesTotal->GetTrueVSize();
}

DGDirac::DGDirac(mfem::ParMesh *pmesh, const DiracSolution *solution, int order,
    bool useRegularization, double alpha, double beta, double gamma) :
    m_order(order), m_offsets(nBlocks + 1), m_solution(solution), m_useRegularization(useRegularization),
    m_alpha(alpha), m_beta(beta), m_gamma(gamma)
{
    // Make sure that given solution matches 'useRegularization' flag
    if (!m_solution || m_solution->regularized() != m_useRegularization)
    {
        throw std::runtime_error("Invalid solution encountered");
    }
    initFES(pmesh);
}

mfem::ParGridFunction DGDirac::solve(double rtol, double atol, int maxIter)
{
    // Prepare global (fully-assembled) system
    mfem::BlockOperator systemMat (m_offsets);
    assembleSystemMatrix(systemMat);
        
    const mfem::BlockVector rhs = assembleRHSVector();
    
    mfem::ParGridFunction u (m_fesTotal.get());  // solution
    u = 0.0;
    
    // Initialize (matrix-free) preconditioner
    mfem::BlockDiagonalPreconditioner prec (m_offsets);
    for (int i = 0; i < nBlocks; ++i)
    {
        // Approximate inverse of diagonal blocks using AMG
        mfem::HypreBoomerAMG *B_iInv = new mfem::HypreBoomerAMG(
            reinterpret_cast<const mfem::HypreParMatrix &>(systemMat.GetBlock(i, i))
        );
        B_iInv->SetPrintLevel(0);  // no preconditioner output
        
        prec.SetDiagonalBlock(i, B_iInv);
    }
    prec.owns_blocks = true;
    
    mfem::GMRESSolver solver (MPI_COMM_WORLD);
    solver.SetRelTol(rtol);
    solver.SetAbsTol(atol);
    solver.SetMaxIter(maxIter);
    solver.SetKDim(200);  // GMRES m parameter
    solver.SetPrintLevel(mfem::IterativeSolver::PrintLevel()
        .FirstAndLast()
        .Errors()
        .Warnings()
    );
    // Note: Need to set preconditioner BEFORE operator
    solver.SetPreconditioner(prec);
    solver.SetOperator(systemMat);  // calls also SetOperator on prec
    solver.Mult(rhs, u);  // iteratively solve system
    
    return u;
}

double DGDirac::computeL2Error(const mfem::ParGridFunction &solution, 
    bool saveExact /* = false */) const
{
    if (!m_solution)
    {
        throw std::runtime_error("Missing manufactured solution");
    }
    
    mfem::VectorFunctionCoefficient U_exact (totalVDim, 
        [this] (const mfem::Vector &x, mfem::Vector &v)
        {
            v(0) = m_solution->U0(x);
            mfem::Vector v1 (v, 1, 3);  // offset 1, 3D
            m_solution->U1(x, v1);
            mfem::Vector v2 (v, 4, 3);  // offset 4, 3D
            m_solution->U2(x, v2);
            v(7) = m_solution->U3(x);
        }
    );
    
    if (saveExact)
    {
        mfem::ParGridFunction u_gf (m_fesTotal.get());
        u_gf.ProjectCoefficient(U_exact);
        u_gf.Save("solution_exact.gf", 8);
    }
    
    return solution.ComputeL2Error(U_exact);
}

// Assemble Sparse matrices associated with bilinear forms below
// for 3D vectors of scalar FEs using 1D version. 
// Out:
// Arow --> (-1) * <u.n, v> (u is vector of scalar FE)
// Acol --> (-1) * <u, v.n> (v is vector of scalar FE)
//
// Note: Caller needs to deallocate Arow and Acol
void DGDirac::assembleVectorBoundaryDot(mfem::HypreParMatrix **Arow,
                                        mfem::HypreParMatrix **Acol)
{    
    mfem::Array2D<mfem::HypreParMatrix *> blockRow (1, dim);
    mfem::Array2D<mfem::HypreParMatrix *> blockCol (dim, 1);
    
    mfem::Vector ek (dim); // k-th cardinal basis vector
    for (int i = 0; i < dim; ++i)
    {
        ek = 0.0;  // initialize
        ek(i) = -1.0;  // negate since we want to subtract later (operator-= is not supported)
                
        mfem::VectorConstantCoefficient u (ek);
        mfem::ParBilinearForm a (m_fesScalar.get());
        // Assemble sparse matrix A_k by evaluating (-1) * (u * n_k^1, v)
        a.AddBdrFaceIntegrator(new dgdirac::BoundaryDotIntegrator(u));
        a.Assemble();
        a.Finalize();
        // Transfer pointer from Bilinearform
        mfem::HypreParMatrix *pmat = a.ParallelAssemble();
        // Set respective blocks (using the SAME pointer)
        blockRow(0, i) = pmat;
        blockCol(i, 0) = pmat;
    }
    // Copy data to new (monolithic) sparse matrices containing all A_k
    // (u . n, v) (u is vector of scalar FE)
    *Arow = mfem::HypreParMatrixFromBlocks(blockRow); // (A_1 A_2 A_3)
    // (u, v . n) (v is vector of scalar FE)
    *Acol = mfem::HypreParMatrixFromBlocks(blockCol); // (A_1 ; A_2 ; A_3)
    
    // Cleanup allocated matrices (no longer used)
    for (int i = 0; i < dim; ++i)
    {
        const mfem::HypreParMatrix *pmat = blockRow(0, i);
        delete pmat;
    }
}

// Assemble Sparse matrices associated with bilinear forms below
// for 3D vectors of scalar FEs using 1D version. 
// Out:
// Arow --> (-1) * <[u].n, {v}> (u is vector of scalar FE)
// Acol --> (-1) * <[u], {v}.n> (v is vector of scalar FE)
//
// Note: Caller needs to deallocate Arow and Acol
void DGDirac::assembleVectorDGTrace(mfem::HypreParMatrix **Arow, 
                                    mfem::HypreParMatrix **Acol)
{    
    mfem::Array2D<mfem::HypreParMatrix *> blockRow (1, dim);
    mfem::Array2D<mfem::HypreParMatrix *> blockCol (dim, 1);
    
    mfem::Vector ek (dim); // k-th cardinal basis vector
    for (int i = 0; i < dim; ++i)
    {
        ek = 0.0;  // initialize
        ek(i) = 1.0;
                
        mfem::VectorConstantCoefficient u (ek);
        mfem::ParBilinearForm a (m_fesScalar.get());
        // Assemble sparse matrix A_k by evaluating (-1) * <[u]*n_k^1, {v}>
        // Transpose to go from <{u}*n_k^1, [v]> --> <[u]*n_k^1, {v}>
        a.AddInteriorFaceIntegrator(new mfem::TransposeIntegrator(
            new mfem::DGTraceIntegrator(u, -1.0, 0.0)
        ));
        a.Assemble();
        a.Finalize();
        // Transfer pointer from Bilinearform
        mfem::HypreParMatrix *pmat = a.ParallelAssemble();
        // Set respective blocks (using the SAME pointer)
        blockRow(0, i) = pmat;
        blockCol(i, 0) = pmat;
    }
    // Copy data to new (monolithic) sparse matrices containing all A_k
    // <[u].n, {v}> (u is vector of scalar FE)
    *Arow = mfem::HypreParMatrixFromBlocks(blockRow); // (A_1 A_2 A_3)
    // <[u], {v}.n> (v is vector of scalar FE)
    *Acol = mfem::HypreParMatrixFromBlocks(blockCol); // (A_1 ; A_2 ; A_3)
    
    // Cleanup allocated matrices (no longer used)
    for (int i = 0; i < dim; ++i)
    {
        const mfem::HypreParMatrix *pmat = blockRow(0, i);
        delete pmat;
    }
}

DGDiracT::DGDiracT(mfem::ParMesh *pmesh, const DiracDataT *data, 
    int order /* = 1 */, bool useRegularization /* = true */,
    double alpha /* = 1.0 */, double beta /* = -1.0 */, double gamma /* = 1.0 */) : 
        DGDirac(pmesh, order, useRegularization, alpha, beta, gamma), m_data(data)
{
    if (!data)
    {
        throw std::runtime_error("Require non-NULL boundary data");
    }
    
    // Initialize coefficients using data 
    F0 = std::make_unique<mfem::FunctionCoefficient>(
        [this] (const mfem::Vector &x) -> double { return m_data->F0(x); }
    );
    F1 = std::make_unique<mfem::VectorFunctionCoefficient>(dim,
        [this] (const mfem::Vector &x, mfem::Vector &v) { m_data->F1(x, v); }
    );
    F2 = std::make_unique<mfem::VectorFunctionCoefficient>(dim,
        [this] (const mfem::Vector &x, mfem::Vector &v) { m_data->F2(x, v); }
    );
    F3 = std::make_unique<mfem::FunctionCoefficient>(
        [this] (const mfem::Vector &x) -> double { return m_data->F3(x); }
    );
    
    b0 = std::make_unique<mfem::FunctionCoefficient>(
        [this] (const mfem::Vector &x) -> double { return m_data->b0(x); }
    );
    b0_scaled = std::make_unique<mfem::FunctionCoefficient>(
        [this] (const mfem::Vector &x) -> double { return m_alpha / 2.0 * m_data->b0(x); }
    );
    b1 = std::make_unique<mfem::VectorFunctionCoefficient>(dim,
        [this] (const mfem::Vector &x, mfem::Vector &v) { m_data->b1(x, v); }
    );
    b1_negated = std::make_unique<mfem::VectorFunctionCoefficient>(dim,
        [this] (const mfem::Vector &x, mfem::Vector &v) { m_data->b1(x, v); v *= -1.0; }
    );
    b2 = std::make_unique<mfem::FunctionCoefficient>(
        [this] (const mfem::Vector &x) -> double { return m_data->b2(x); }
    );
    b2_negated = std::make_unique<mfem::FunctionCoefficient>(
        [this] (const mfem::Vector &x) -> double { return -m_data->b2(x); }
    );    
}

DGDiracT::DGDiracT(mfem::ParMesh *pmesh, const DiracSolution *solution, 
    int order /* = 1 */, bool useRegularization /* = true */,
    double alpha /* = 1.0 */, double beta /* = -1.0 */, double gamma /* = 1.0 */) :
        DGDirac(pmesh, solution, order, useRegularization, alpha, beta, gamma)
{
    if (!solution)
    {
        throw std::runtime_error("Require non-NULL manufactured solution");
    }
    
    // Initialize coefficients from (manufactured) solution
    F0 = std::make_unique<mfem::FunctionCoefficient>(
        [this] (const mfem::Vector &x) -> double { return m_solution->F0(x); }
    );
    F1 = std::make_unique<mfem::VectorFunctionCoefficient>(dim,
        [this] (const mfem::Vector &x, mfem::Vector &v) { m_solution->F1(x, v); }
    );
    F2 = std::make_unique<mfem::VectorFunctionCoefficient>(dim,
        [this] (const mfem::Vector &x, mfem::Vector &v) { m_solution->F2(x, v); }
    );
    F3 = std::make_unique<mfem::FunctionCoefficient>(
        [this] (const mfem::Vector &x) -> double { return m_solution->F3(x); }
    );
    
    b0 = std::make_unique<mfem::FunctionCoefficient>(
        [this] (const mfem::Vector &x) -> double { return m_solution->U0(x); }
    );
    b0_scaled = std::make_unique<mfem::FunctionCoefficient>(
        [this] (const mfem::Vector &x) -> double { return m_alpha / 2.0 * m_solution->U0(x); }
    );
    b1 = std::make_unique<dgdirac::TangentTraceFunctionCoefficient>(dim,
        [this] (const mfem::Vector &x, mfem::Vector &v) { m_solution->U1(x, v); }
    );
    b1_negated = std::make_unique<dgdirac::TangentTraceFunctionCoefficient>(dim,
        [this] (const mfem::Vector &x, mfem::Vector &v) { m_solution->U1(x, v); v *= -1.0; }
    );
    b2 = std::make_unique<dgdirac::NormalTraceFunctionCoefficient>(
        [this] (const mfem::Vector &x, mfem::Vector &v) { m_solution->U2(x, v); }
    );
    b2_negated = std::make_unique<dgdirac::NormalTraceFunctionCoefficient>(
        [this] (const mfem::Vector &x, mfem::Vector &v) { m_solution->U2(x, v); v *= -1.0; }
    );    
}

DGDiracR::DGDiracR(mfem::ParMesh *pmesh, const DiracDataR *data, 
    int order /* = 1 */, bool useRegularization /* = true */,
    double alpha /* = 1.0 */, double beta /* = -1.0 */, double gamma /* = 1.0 */) : 
        DGDirac(pmesh, order, useRegularization, alpha, beta, gamma), m_data(data)
{
    if (!data)
    {
        throw std::runtime_error("Require non-NULL boundary data");
    }
    
    // Initialize coefficients using data 
    F0 = std::make_unique<mfem::FunctionCoefficient>(
        [this] (const mfem::Vector &x) -> double { return m_data->F0(x); }
    );
    F1 = std::make_unique<mfem::VectorFunctionCoefficient>(dim,
        [this] (const mfem::Vector &x, mfem::Vector &v) { m_data->F1(x, v); }
    );
    F2 = std::make_unique<mfem::VectorFunctionCoefficient>(dim,
        [this] (const mfem::Vector &x, mfem::Vector &v) { m_data->F2(x, v); }
    );
    F3 = std::make_unique<mfem::FunctionCoefficient>(
        [this] (const mfem::Vector &x) -> double { return m_data->F3(x); }
    );
    
    a1 = std::make_unique<mfem::FunctionCoefficient>(
        [this] (const mfem::Vector &x) -> double { return m_data->a1(x); }
    );
    a1_negated = std::make_unique<mfem::FunctionCoefficient>(
        [this] (const mfem::Vector &x) -> double { return -m_data->a1(x); }
    );
    a2 = std::make_unique<mfem::VectorFunctionCoefficient>(dim,
        [this] (const mfem::Vector &x, mfem::Vector &v) { m_data->a2(x, v); }
    );
    a3 = std::make_unique<mfem::FunctionCoefficient>(
        [this] (const mfem::Vector &x) -> double { return m_data->a3(x); }
    );
    a3_scaled = std::make_unique<mfem::FunctionCoefficient>(
        [this] (const mfem::Vector &x) -> double { return m_alpha / 2.0 * m_data->a3(x); }
    );    
}

DGDiracR::DGDiracR(mfem::ParMesh *pmesh, const DiracSolution *solution, 
    int order /* = 1 */, bool useRegularization /* = true */,
    double alpha /* = 1.0 */, double beta /* = -1.0 */, double gamma /* = 1.0 */) :    
        DGDirac(pmesh, solution, order, useRegularization, alpha, beta, gamma)
{
    if (!solution)
    {
        throw std::runtime_error("Require non-NULL manufactured solution");
    }
    
    // Initialize coefficients from (manufactured) solution
    F0 = std::make_unique<mfem::FunctionCoefficient>(
        [this] (const mfem::Vector &x) -> double { return m_solution->F0(x); }
    );
    F1 = std::make_unique<mfem::VectorFunctionCoefficient>(dim,
        [this] (const mfem::Vector &x, mfem::Vector &v) { m_solution->F1(x, v); }
    );
    F2 = std::make_unique<mfem::VectorFunctionCoefficient>(dim,
        [this] (const mfem::Vector &x, mfem::Vector &v) { m_solution->F2(x, v); }
    );
    F3 = std::make_unique<mfem::FunctionCoefficient>(
        [this] (const mfem::Vector &x) -> double { return m_solution->F3(x); }
    );
    
    a1 = std::make_unique<dgdirac::NormalTraceFunctionCoefficient>(
        [this] (const mfem::Vector &x, mfem::Vector& v) { m_solution->U1(x, v); }
    );
    a1_negated = std::make_unique<dgdirac::NormalTraceFunctionCoefficient>(
        [this] (const mfem::Vector &x, mfem::Vector& v) { m_solution->U1(x, v); v *= -1.0; }
    );
    a2 = std::make_unique<dgdirac::TangentTraceFunctionCoefficient>(dim,
        [this] (const mfem::Vector &x, mfem::Vector &v) { m_solution->U2(x, v); }
    );
    a3 = std::make_unique<mfem::FunctionCoefficient>(
        [this] (const mfem::Vector &x) -> double { return m_solution->U3(x); }
    );
    a3_scaled = std::make_unique<mfem::FunctionCoefficient>(
        [this] (const mfem::Vector &x) -> double { return m_alpha / 2.0 * m_solution->U3(x); }
    );
}

/* systemMat = 
 *       U_0   U_1   U_2   U_3
 * V_0 | B_0 | C_0 |  0  |  0  |
 * V_1 | A_1 | B_1 | C_1 |  0  |
 * V_2 |  0  | A_2 | B_2 | C_2 |
 * V_3 |  0  |  0  | A_3 | B_3 |
 */
void DGDiracT::assembleSystemMatrix(mfem::BlockOperator &systemMat)
{
    systemMat.owns_blocks = true;

    mfem::ConstantCoefficient negative (-1.0);
    mfem::ConstantCoefficient c_alpha (m_alpha / 2.0);
    mfem::ConstantCoefficient c_beta (-m_beta / 2.0);
    mfem::ConstantCoefficient c_gamma (m_gamma / 2.0);
    // Assemble individual sparse matrix blocks of system matrix
    // Note: Default assembly level is LEGACY (essentially same as FULL here)
    // a_h^{0,0} --> B_0
    mfem::ParBilinearForm a00 (m_fesScalar.get());
    if (m_useRegularization)
    {
        a00.AddDomainIntegrator(new mfem::MassIntegrator);
    }
    a00.AddBdrFaceIntegrator(new mfem::BoundaryMassIntegrator(c_alpha));
    a00.AddInteriorFaceIntegrator(new dgdirac::DGTraceDiffIntegrator(m_fesScalar->GetVDim()));
    a00.Assemble();
    a00.Finalize();
    systemMat.SetBlock(0, 0, a00.ParallelAssemble());  // B_0
    
    // a_h^{1,1} --> B_1
    mfem::ParBilinearForm a11 (m_fesVector.get());
    if (m_useRegularization)
    {
        a11.AddDomainIntegrator(new mfem::VectorMassIntegrator);
    }
    a11.AddBdrFaceIntegrator(new dgdirac::BoundaryCrossCrossIntegrator(c_beta));
    a11.AddInteriorFaceIntegrator(new dgdirac::DGTraceDiffIntegrator(m_fesVector->GetVDim()));
    a11.Assemble();
    a11.Finalize();
    systemMat.SetBlock(1, 1, a11.ParallelAssemble());  // B_1
    
    // a_h^{2,2} --> B_2
    mfem::ParBilinearForm a22 (m_fesVector.get());
    if (m_useRegularization)
    {
        a22.AddDomainIntegrator(new mfem::VectorMassIntegrator);
    }
    a22.AddBdrFaceIntegrator(new dgdirac::BoundaryDotDotIntegrator(c_gamma));
    a22.AddInteriorFaceIntegrator(new dgdirac::DGTraceDiffIntegrator(m_fesVector->GetVDim()));
    a22.Assemble();
    a22.Finalize();
    systemMat.SetBlock(2, 2, a22.ParallelAssemble());  // B_2
    
    // a_h^{3,3} --> B_3
    mfem::ParBilinearForm a33 (m_fesScalar.get());
    if (m_useRegularization)
    {
        a33.AddDomainIntegrator(new mfem::MassIntegrator);
    }
    a33.AddInteriorFaceIntegrator(new dgdirac::DGTraceDiffIntegrator(m_fesScalar->GetVDim()));
    a33.Assemble();
    a33.Finalize();
    systemMat.SetBlock(3, 3, a33.ParallelAssemble());  // B_3
    
    mfem::HypreParMatrix *temp = nullptr;  // intermediate addition result
    // Note: Scalability to large number of MPI processors is limited
    //       due to communication overhead of mfem::HypreParMatrixFromBlocks()
    // Assemble (-1) * ([u] . n^1, {v}) and (-1) * ([u], {v} . n^1) 
    mfem::HypreParMatrix *DGrow = nullptr, *DGcol = nullptr;
    assembleVectorDGTrace(&DGrow, &DGcol);
    // Assemble (-1) * (u . n, v) and (-1) * (u, v . n)
    mfem::HypreParMatrix *Bdrow = nullptr, *Bdcol = nullptr;
    assembleVectorBoundaryDot(&Bdrow, &Bdcol);
    
    // a_h^{0,1}(V_0, U_1) --> C_0
    mfem::ParMixedBilinearForm a01 (m_fesVector.get(), m_fesScalar.get());
    a01.AddDomainIntegrator(new mfem::VectorDivergenceIntegrator);
    a01.Assemble();
    a01.Finalize();
    mfem::HypreParMatrix *M01 = a01.ParallelAssemble();
    // - ([U_1] . n^1, {V_0})
    systemMat.SetBlock(0, 1, mfem::ParAdd(M01, DGrow));  // C_0
    // Cleanup
    delete M01;
    
    // a_h^{1,0}(V_1, U_0) --> A_1
    mfem::ParMixedBilinearForm a10 (m_fesScalar.get(), m_fesVector.get());
    a10.AddDomainIntegrator(new mfem::GradientIntegrator);
    a10.Assemble();
    a10.Finalize();
    mfem::HypreParMatrix *M10 = a10.ParallelAssemble();
    temp = mfem::ParAdd(M10, DGcol);  // - ([U_0], {V_1} . n^1)
    // - (U_0, V_1 . n)
    systemMat.SetBlock(1, 0, mfem::ParAdd(temp, Bdcol));  // A_1
    // Cleanup
    delete M10;
    delete temp;
    
    // a_h^{2,3}(V_2, U_3) --> C_2
    mfem::ParMixedBilinearForm a23 (m_fesScalar.get(), m_fesVector.get());
    a23.AddDomainIntegrator(new mfem::GradientIntegrator);
    a23.Assemble();
    a23.Finalize();
    mfem::HypreParMatrix *M23 = a23.ParallelAssemble();
    // - ([U_3], {V_2} . n^1)
    systemMat.SetBlock(2, 3, mfem::ParAdd(M23, DGcol));  // C_2
    // Cleanup
    delete M23;
    
    // a_h^{3,2)(V_3, U_2) --> A_3
    mfem::ParMixedBilinearForm a32 (m_fesVector.get(), m_fesScalar.get());
    a32.AddDomainIntegrator(new mfem::VectorDivergenceIntegrator);
    a32.Assemble();
    a32.Finalize();
    mfem::HypreParMatrix *M32 = a32.ParallelAssemble();
    temp = mfem::ParAdd(M32, DGrow);  // - ([U_2] . n^1, {V_3})
    // - (U_2 . n, V_3)
    systemMat.SetBlock(3, 2, mfem::ParAdd(temp, Bdrow));  // A_3
    // Cleanup
    delete M32;
    delete temp;
    
    // Cleanup
    delete DGrow;
    delete DGcol;
    delete Bdrow;
    delete Bdcol;
    
    // a_h^{1,2}(V_1, U_2) --> C_1
    mfem::ParBilinearForm a12 (m_fesVector.get());
    a12.AddDomainIntegrator(new dgdirac::VectorCurlIntegrator);
    a12.AddInteriorFaceIntegrator(new dgdirac::DGTraceCrossIntegrator);
    a12.Assemble();
    a12.Finalize();
    systemMat.SetBlock(1, 2, a12.ParallelAssemble());  // C_1
    
    // a_h^{2,1}(V_2, U_1) --> A_2
    mfem::ParBilinearForm a21 (m_fesVector.get());
    a21.AddDomainIntegrator(new dgdirac::VectorCurlIntegrator(negative));
    a21.AddBdrFaceIntegrator(new dgdirac::BoundaryCrossIntegrator(negative));
    a21.AddInteriorFaceIntegrator(new dgdirac::DGTraceCrossIntegrator(negative));
    a21.Assemble();
    a21.Finalize();
    systemMat.SetBlock(2, 1, a21.ParallelAssemble());  // A_2
}

/* systemMat = 
 *       U_0   U_1   U_2   U_3
 * V_0 | B_0 | C_0 |  0  |  0  |
 * V_1 | A_1 | B_1 | C_1 |  0  |
 * V_2 |  0  | A_2 | B_2 | C_2 |
 * V_3 |  0  |  0  | A_3 | B_3 |
 */
void DGDiracR::assembleSystemMatrix(mfem::BlockOperator &systemMat)
{
    systemMat.owns_blocks = true;

    mfem::ConstantCoefficient negative (-1.0);
    mfem::ConstantCoefficient c_alpha (m_alpha / 2.0);
    mfem::ConstantCoefficient c_beta (-m_beta / 2.0);
    mfem::ConstantCoefficient c_gamma (m_gamma / 2.0);
    // Assemble individual sparse matrix blocks of system matrix
    // Note: Default assembly level is LEGACY (essentially same as FULL here)
    // a_h^{0,0} --> B_0
    mfem::ParBilinearForm a00 (m_fesScalar.get());
    if (m_useRegularization)
    {
        a00.AddDomainIntegrator(new mfem::MassIntegrator);
    }
    a00.AddInteriorFaceIntegrator(new dgdirac::DGTraceDiffIntegrator(m_fesScalar->GetVDim()));
    a00.Assemble();
    a00.Finalize();
    systemMat.SetBlock(0, 0, a00.ParallelAssemble());  // B_0
    
    // a_h^{1,1} --> B_1
    mfem::ParBilinearForm a11 (m_fesVector.get());
    if (m_useRegularization)
    {
        a11.AddDomainIntegrator(new mfem::VectorMassIntegrator);
    }
    a11.AddBdrFaceIntegrator(new dgdirac::BoundaryDotDotIntegrator(c_gamma));
    a11.AddInteriorFaceIntegrator(new dgdirac::DGTraceDiffIntegrator(m_fesVector->GetVDim()));
    a11.Assemble();
    a11.Finalize();
    systemMat.SetBlock(1, 1, a11.ParallelAssemble());  // B_1
    
    // a_h^{2,2} --> B_2
    mfem::ParBilinearForm a22 (m_fesVector.get());
    if (m_useRegularization)
    {
        a22.AddDomainIntegrator(new mfem::VectorMassIntegrator);
    }
    a22.AddBdrFaceIntegrator(new dgdirac::BoundaryCrossCrossIntegrator(c_beta));
    a22.AddInteriorFaceIntegrator(new dgdirac::DGTraceDiffIntegrator(m_fesVector->GetVDim()));
    a22.Assemble();
    a22.Finalize();
    systemMat.SetBlock(2, 2, a22.ParallelAssemble());  // B_2
    
    // a_h^{3,3} --> B_3
    mfem::ParBilinearForm a33 (m_fesScalar.get());
    if (m_useRegularization)
    {
        a33.AddDomainIntegrator(new mfem::MassIntegrator);
    }
    a33.AddBdrFaceIntegrator(new mfem::BoundaryMassIntegrator(c_alpha));
    a33.AddInteriorFaceIntegrator(new dgdirac::DGTraceDiffIntegrator(m_fesScalar->GetVDim()));
    a33.Assemble();
    a33.Finalize();
    systemMat.SetBlock(3, 3, a33.ParallelAssemble());  // B_3
    
    mfem::HypreParMatrix *temp = nullptr;  // intermediate addition result
    // Note: Scalability to large number of MPI processors is limited
    //       due to communication overhead of mfem::HypreParMatrixFromBlocks()
    // Assemble (-1) * ([u] . n^1, {v}) and (-1) * ([u], {v} . n^1) 
    mfem::HypreParMatrix *DGrow = nullptr, *DGcol = nullptr;
    assembleVectorDGTrace(&DGrow, &DGcol);
    // Assemble (-1) * (u . n, v) and (-1) * (u, v . n)
    mfem::HypreParMatrix *Bdrow = nullptr, *Bdcol = nullptr;
    assembleVectorBoundaryDot(&Bdrow, &Bdcol);
    
    // a_h^{0,1}(V_0, U_1) --> C_0
    mfem::ParMixedBilinearForm a01 (m_fesVector.get(), m_fesScalar.get());
    a01.AddDomainIntegrator(new mfem::VectorDivergenceIntegrator);
    a01.Assemble();
    a01.Finalize();
    mfem::HypreParMatrix *M01 = a01.ParallelAssemble();
    // - ([U_1] . n^1, {V_0})
    temp = mfem::ParAdd(M01, DGrow);
    // - (U1 . n, V0)
    systemMat.SetBlock(0, 1, mfem::ParAdd(temp, Bdrow));  // C_0
    // Cleanup
    delete M01;
    delete temp;
    
    // a_h^{1,0}(V_1, U_0) --> A_1
    mfem::ParMixedBilinearForm a10 (m_fesScalar.get(), m_fesVector.get());
    a10.AddDomainIntegrator(new mfem::GradientIntegrator);
    a10.Assemble();
    a10.Finalize();
    mfem::HypreParMatrix *M10 = a10.ParallelAssemble();
    // - ([U_0], {V_1} . n^1)
    systemMat.SetBlock(1, 0, mfem::ParAdd(M10, DGcol));  // A_1
    // Cleanup
    delete M10;
    
    // a_h^{2,3}(V_2, U_3) --> C_2
    mfem::ParMixedBilinearForm a23 (m_fesScalar.get(), m_fesVector.get());
    a23.AddDomainIntegrator(new mfem::GradientIntegrator);
    a23.Assemble();
    a23.Finalize();
    mfem::HypreParMatrix *M23 = a23.ParallelAssemble();
    // - ([U_3], {V_2} . n^1)
    temp = mfem::ParAdd(M23, DGcol);
    // - (U3, V2 . n)
    systemMat.SetBlock(2, 3, mfem::ParAdd(temp, Bdcol));  // C_2
    // Cleanup
    delete M23;
    delete temp;
    
    // a_h^{3,2)(V_3, U_2) --> A_3
    mfem::ParMixedBilinearForm a32 (m_fesVector.get(), m_fesScalar.get());
    a32.AddDomainIntegrator(new mfem::VectorDivergenceIntegrator);
    a32.Assemble();
    a32.Finalize();
    mfem::HypreParMatrix *M32 = a32.ParallelAssemble();
    // - ([U_2] . n^1, {V_3})
    systemMat.SetBlock(3, 2, mfem::ParAdd(M32, DGrow));  // A_3
    // Cleanup
    delete M32;
    
    // Cleanup
    delete DGrow;
    delete DGcol;
    delete Bdrow;
    delete Bdcol;
    
    // a_h^{1,2}(V_1, U_2) --> C_1
    mfem::ParBilinearForm a12 (m_fesVector.get());
    a12.AddDomainIntegrator(new dgdirac::VectorCurlIntegrator);
    a12.AddBdrFaceIntegrator(new dgdirac::BoundaryCrossIntegrator);
    a12.AddInteriorFaceIntegrator(new dgdirac::DGTraceCrossIntegrator);
    a12.Assemble();
    a12.Finalize();
    systemMat.SetBlock(1, 2, a12.ParallelAssemble());  // C_1
    
    // a_h^{2,1}(V_2, U_1) --> A_2
    mfem::ParBilinearForm a21 (m_fesVector.get());
    a21.AddDomainIntegrator(new dgdirac::VectorCurlIntegrator(negative));
    a21.AddInteriorFaceIntegrator(new dgdirac::DGTraceCrossIntegrator(negative));
    a21.Assemble();
    a21.Finalize();
    systemMat.SetBlock(2, 1, a21.ParallelAssemble());  // A_2
}

/* rhs =
 *        | L_0 |
 *        | L_1 |
 *        | L_2 |
 *        | L_3 |
 */
mfem::BlockVector DGDiracT::assembleRHSVector()
{
    mfem::BlockVector rhs (m_offsets);
    
    // Assemble individual blocks of r.h.s. vector from linear form
    // Note: Should maybe use 'overkill' quadrature for integrands
    // l^{0}(V_0) --> L_0
    mfem::ParLinearForm l0 (m_fesScalar.get());
    l0.AddDomainIntegrator(new mfem::DomainLFIntegrator(*F0));
    l0.AddBdrFaceIntegrator(new mfem::BoundaryLFIntegrator(*b0_scaled));
    l0.Assemble();
    l0.ParallelAssemble(rhs.GetBlock(0));
    
    // l^{1}(V_1) --> L_1
    mfem::ParLinearForm l1 (m_fesVector.get());
    l1.AddDomainIntegrator(new mfem::VectorDomainLFIntegrator(*F1));
    l1.AddBdrFaceIntegrator(new dgdirac::VectorBoundaryCustomFluxLFIntegrator(*b0, -1.0));
    l1.AddBdrFaceIntegrator(new dgdirac::VectorBoundaryTangentLFIntegrator(*b1, -m_beta / 2.0));
    l1.Assemble();
    l1.ParallelAssemble(rhs.GetBlock(1));
    
    // l^{2}(V_2) --> L_2
    mfem::ParLinearForm l2 (m_fesVector.get());
    l2.AddDomainIntegrator(new mfem::VectorDomainLFIntegrator(*F2));
    l2.AddBdrFaceIntegrator(new dgdirac::VectorBoundaryCustomFluxLFIntegrator(*b2, m_gamma / 2.0));
    l2.AddBdrFaceIntegrator(new mfem::VectorBoundaryLFIntegrator(*b1_negated));
    l2.Assemble();
    l2.ParallelAssemble(rhs.GetBlock(2));
    
    // l^{3}(V_3) --> L_3
    mfem::ParLinearForm l3 (m_fesScalar.get());
    l3.AddDomainIntegrator(new mfem::DomainLFIntegrator(*F3));
    l3.AddBdrFaceIntegrator(new mfem::BoundaryLFIntegrator(*b2_negated));
    l3.Assemble();
    l3.ParallelAssemble(rhs.GetBlock(3));
    
    return rhs;
}

/* rhs =
 *        | L_0 |
 *        | L_1 |
 *        | L_2 |
 *        | L_3 |
 */
mfem::BlockVector DGDiracR::assembleRHSVector()
{
    mfem::BlockVector rhs (m_offsets);
    
    // Assemble individual blocks of r.h.s. vector from linear form
    // Note: Should maybe use 'overkill' quadrature for integrands
    // l^{0}(V_0) --> L_0
    mfem::ParLinearForm l0 (m_fesScalar.get());
    l0.AddDomainIntegrator(new mfem::DomainLFIntegrator(*F0));
    l0.AddBdrFaceIntegrator(new mfem::BoundaryLFIntegrator(*a1_negated));
    l0.Assemble();
    l0.ParallelAssemble(rhs.GetBlock(0));
    
    // l^{1}(V_1) --> L_1
    mfem::ParLinearForm l1 (m_fesVector.get());
    l1.AddDomainIntegrator(new mfem::VectorDomainLFIntegrator(*F1));
    l1.AddBdrFaceIntegrator(new dgdirac::VectorBoundaryCustomFluxLFIntegrator(*a1, m_gamma / 2.0));
    l1.AddBdrFaceIntegrator(new mfem::VectorBoundaryLFIntegrator(*a2));
    l1.Assemble();
    l1.ParallelAssemble(rhs.GetBlock(1));
    
    // l^{2}(V_2) --> L_2
    mfem::ParLinearForm l2 (m_fesVector.get());
    l2.AddDomainIntegrator(new mfem::VectorDomainLFIntegrator(*F2));
    l2.AddBdrFaceIntegrator(new dgdirac::VectorBoundaryTangentLFIntegrator(*a2, -m_beta / 2.0));
    l2.AddBdrFaceIntegrator(new dgdirac::VectorBoundaryCustomFluxLFIntegrator(*a3, -1.0));
    l2.Assemble();
    l2.ParallelAssemble(rhs.GetBlock(2));
    
    // l^{3}(V_3) --> L_3
    mfem::ParLinearForm l3 (m_fesScalar.get());
    l3.AddDomainIntegrator(new mfem::DomainLFIntegrator(*F3));
    l3.AddBdrFaceIntegrator(new mfem::BoundaryLFIntegrator(*a3_scaled));
    l3.Assemble();
    l3.ParallelAssemble(rhs.GetBlock(3));
    
    return rhs;
}
