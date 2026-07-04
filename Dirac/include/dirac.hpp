#ifndef DIRAC_HPP
#define DIRAC_HPP

#include "mfem.hpp"

#include <memory>

// Forward declarations
class DiracDataT;
class DiracDataR;
class DiracSolution;

class DGDirac
{
public:
    // Note: ParMesh pointer needs to remain valid throughout lifetime of DGDirac object
    DGDirac(mfem::ParMesh *pmesh, int order, bool useRegularization, 
        double alpha, double beta, double gamma);
    DGDirac(mfem::ParMesh *pmesh, const DiracSolution *solution, int order,
        bool useRegularization, double alpha, double beta, double gamma);
    
    mfem::ParGridFunction solve(double rtol, double atol, int maxIter);
    
    double computeL2Error(const mfem::ParGridFunction &solution, bool saveExact = false) const;
    
    int problemDimension() const;
    
    virtual ~DGDirac() = default;
private:
    void initFES(mfem::ParMesh *pmesh);
    // FE collection (DG / L2)
    std::unique_ptr<mfem::FiniteElementCollection> m_fec = nullptr;

protected:
    // Pure virtual methods responsible for assembling full LSE
    virtual void assembleSystemMatrix(mfem::BlockOperator &systemMat) = 0;
    virtual mfem::BlockVector assembleRHSVector() = 0;
    // Helper methods for assembling specialized bilinear forms
    void assembleVectorBoundaryDot(mfem::HypreParMatrix **Arow,
                                   mfem::HypreParMatrix **Acol);
    void assembleVectorDGTrace(mfem::HypreParMatrix **Arow,
                               mfem::HypreParMatrix **Acol);
    
    int m_order;  // total polynomial degree of DG basis functions
    mfem::Array<int> m_offsets;  // offsets of different components/blocks
    std::unique_ptr<const DiracSolution> m_solution = nullptr;
    const bool m_useRegularization;  // Turn on or off regularization terms (positivity)
    // FE spaces for different solution components
    std::unique_ptr<mfem::ParFiniteElementSpace> m_fesScalar = nullptr;  // (1D): U_0, U_3
    std::unique_ptr<mfem::ParFiniteElementSpace> m_fesVector = nullptr;  // (3D): U_1, U_2
    std::unique_ptr<mfem::ParFiniteElementSpace> m_fesTotal  = nullptr;  // (8D)
    
    // Design parameters for boundary (face) field M_F
    // - Theoretical constraints: alpha, gamma > 0 and beta < 0
    // - Could principally be different for each boundary face (not considered here)
    const double m_alpha;
    const double m_beta;
    const double m_gamma;
    
    // Constants associated with Dirac system
    static constexpr const int dim       = 3;  // 3D in space
    static constexpr const int nBlocks   = 4;  // 4 x 4 block system
    static constexpr const int totalVDim = 8;  // 8 solution components
};

// Discontinuous Galerkin solver for (regularized) Dirac system (T)
class DGDiracT : public DGDirac
{
public:
    // Note: Takes ownership of data and solution respectively
    DGDiracT(mfem::ParMesh *pmesh, const DiracDataT *data, int order = 1, bool useRegularization = true, 
        double alpha = 1.0, double beta = -1.0, double gamma = 1.0);
    DGDiracT(mfem::ParMesh *pmesh, const DiracSolution *solution, int order = 1, bool useRegularization = true,
        double alpha = 1.0, double beta = -1.0, double gamma = 1.0);
        
private:
    void assembleSystemMatrix(mfem::BlockOperator &systemMat);
    mfem::BlockVector assembleRHSVector();
    
    std::unique_ptr<const DiracDataT> m_data = nullptr;
    
    // Function coefficients needed to construct RHS vector
    std::unique_ptr<mfem::Coefficient> F0       = nullptr;
    std::unique_ptr<mfem::VectorCoefficient> F1 = nullptr;
    std::unique_ptr<mfem::VectorCoefficient> F2 = nullptr;
    std::unique_ptr<mfem::Coefficient> F3       = nullptr;
    
    std::unique_ptr<mfem::Coefficient> b0       = nullptr, b0_scaled  = nullptr;
    std::unique_ptr<mfem::VectorCoefficient> b1 = nullptr, b1_negated = nullptr;
    std::unique_ptr<mfem::Coefficient> b2       = nullptr, b2_negated = nullptr;
};

// Discontinuous Galerkin solver for (regularized) Dirac system (R)
class DGDiracR : public DGDirac
{
public:
    // Note: Takes ownership of data and solution respectively
    DGDiracR(mfem::ParMesh *pmesh, const DiracDataR *data, int order = 1, bool useRegularization = true,
        double alpha = 1.0, double beta = -1.0, double gamma = 1.0);
    DGDiracR(mfem::ParMesh *pmesh, const DiracSolution *solution, int order = 1, bool useRegularization = true,
        double alpha = 1.0, double beta = -1.0, double gamma = 1.0);
        
private:
    void assembleSystemMatrix(mfem::BlockOperator &systemMat);
    mfem::BlockVector assembleRHSVector();
    
    std::unique_ptr<const DiracDataR> m_data = nullptr;
    
    // Function coefficients needed to construct RHS vector
    std::unique_ptr<mfem::Coefficient> F0       = nullptr;
    std::unique_ptr<mfem::VectorCoefficient> F1 = nullptr;
    std::unique_ptr<mfem::VectorCoefficient> F2 = nullptr;
    std::unique_ptr<mfem::Coefficient> F3       = nullptr;
    
    std::unique_ptr<mfem::Coefficient> a1       = nullptr, a1_negated = nullptr;
    std::unique_ptr<mfem::VectorCoefficient> a2 = nullptr;
    std::unique_ptr<mfem::Coefficient> a3       = nullptr, a3_scaled  = nullptr;
};


// ABC describing source and boundary data for (regularized) Dirac system (T)
class DiracDataT
{
public:
    // Source data
    virtual double F0(const mfem::Vector &x) const = 0;
    virtual void F1(const mfem::Vector &x, mfem::Vector &v) const = 0;
    virtual void F2(const mfem::Vector &x, mfem::Vector &v) const = 0;
    virtual double F3(const mfem::Vector &x) const = 0;
    
    // Boundary data
    virtual double b0(const mfem::Vector &x) const = 0;
    virtual void b1(const mfem::Vector &x, mfem::Vector &v) const = 0;
    virtual double b2(const mfem::Vector &x) const = 0;
    
    virtual ~DiracDataT() = default;
};

// ABC describing source and boundary data for (regularized) Dirac system (R)
class DiracDataR
{
public:
    // Source data
    virtual double F0(const mfem::Vector &x) const = 0;
    virtual void F1(const mfem::Vector &x, mfem::Vector &v) const = 0;
    virtual void F2(const mfem::Vector &x, mfem::Vector &v) const = 0;
    virtual double F3(const mfem::Vector &x) const = 0;
    
    // Boundary data
    virtual double a1(const mfem::Vector &x) const = 0;
    virtual void a2(const mfem::Vector &x, mfem::Vector &v) const = 0;
    virtual double a3(const mfem::Vector &x) const = 0;
    
    virtual ~DiracDataR() = default;
};

// ABC encapsulating exact (manufactured) solution and derived source data (r.h.s.)
class DiracSolution
{
public:
    // Exact solution (optional) needed for manufactured solution verification
    virtual double U0(const mfem::Vector &x) const = 0;    
    virtual void U1(const mfem::Vector &x, mfem::Vector &v) const = 0;
    virtual void U2(const mfem::Vector &x, mfem::Vector &v) const = 0;
    virtual double U3(const mfem::Vector &x) const = 0;
    
    // Source data as derived from exact solution (computed analytically)
    virtual double F0(const mfem::Vector &x) const = 0;
    virtual void F1(const mfem::Vector &x, mfem::Vector &v) const = 0;
    virtual void F2(const mfem::Vector &x, mfem::Vector &v) const = 0;
    virtual double F3(const mfem::Vector &x) const = 0;
    
    // Returns whether this solution is derived from the regularized
    // Dirac system as opposed to the unregularized variant
    virtual bool regularized() const { return true; }
    
    virtual ~DiracSolution() = default;
};

#endif /* DIRAC_HPP */
