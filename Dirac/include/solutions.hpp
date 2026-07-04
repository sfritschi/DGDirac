#ifndef DIRAC_SOLUTIONS_HPP
#define DIRAC_SOLUTIONS_HPP

#include "mfem.hpp"

#include "factory.hpp"

/*
 * Listing of various manufactured solutions for DG method 
 * of the regularized Dirac equation
 */

/*
 * RHS computed from REGULARIZED Dirac operator:
 * 
 * F0 = U0 + div U1
 * F1 = grad U0 + U1 + curl U2
 * F2 = -curl U1 + U2 + grad U3
 * F3 = div U2 + U3
 */

/*
 * RHS computed from UNREGULARIZED Dirac operator:
 * 
 * F0 = div U1
 * F1 = grad U0 + curl U2
 * F2 = -curl U1 + grad U3
 * F3 = div U2
 */

class LinearDiracSolution : public DiracSolution
{
public:
    // -- Exact (manufactured) solution
    double U0(const mfem::Vector &x) const
    {
        return x(0) + x(1) + x(2);
    }
    
    void U1(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = x(1);
        v(1) = x(2);
        v(2) = x(0);
    }
    
    void U2(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = x(2);
        v(1) = x(0);
        v(2) = x(1);
    }
    
    double U3(const mfem::Vector &x) const
    {
        return 1.0 - x(0) - x(1) - x(2);
    }
    
    // -- Source
    double F0(const mfem::Vector &x) const
    {
        return x(0) + x(1) + x(2);
    }
    
    void F1(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = x(1) + 2.0;
        v(1) = x(2) + 2.0;
        v(2) = x(0) + 2.0;
    }
    
    void F2(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = x(2);
        v(1) = x(0);
        v(2) = x(1);
    }
    
    double F3(const mfem::Vector &x) const
    {
        return 1.0 - x(0) - x(1) - x(2);
    }
};
DIRAC_SOLUTION_REGISTER_CLASS(LinearDiracSolution, "linear")

class ULinearDiracSolution : public DiracSolution
{
public:
    // -- Exact (manufactured) solution
    double U0(const mfem::Vector &x) const
    {
        return x(0) + x(1) + x(2);
    }
    
    void U1(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = x(1);
        v(1) = x(2);
        v(2) = x(0);
    }
    
    void U2(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = x(2);
        v(1) = x(0);
        v(2) = x(1);
    }
    
    double U3(const mfem::Vector &x) const
    {
        return 1.0 - x(0) - x(1) - x(2);
    }
    
    // -- Source
    double F0(const mfem::Vector &x) const
    {
        return 0.0;
    }
    
    void F1(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = 2.0;
        v(1) = 2.0;
        v(2) = 2.0;
    }
    
    void F2(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = 0.0;
        v(1) = 0.0;
        v(2) = 0.0;
    }
    
    double F3(const mfem::Vector &x) const
    {
        return 0.0;
    }
    
    // No regularization
    bool regularized() const override { return false; }
};
DIRAC_SOLUTION_REGISTER_CLASS(ULinearDiracSolution, "ulinear")

class QuadraticDiracSolution : public DiracSolution
{
public:
    // -- Exact (manufactured) solution
    double U0(const mfem::Vector &x) const
    {
        return x(0) * x(0);
    }
    
    void U1(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = x(1) * x(2);
        v(1) = x(2) * x(0);
        v(2) = x(0) * x(1);
    }
    
    void U2(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = x(2) * x(1);
        v(1) = x(0) * x(2);
        v(2) = x(1) * x(0);
    }
    
    double U3(const mfem::Vector &x) const
    {
        return x(0) * x(1);
    }
    
    // -- Source
    double F0(const mfem::Vector &x) const
    {
        return x(0) * x(0);
    }
    
    void F1(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = 2.0 * x(0) + x(1) * x(2);
        v(1) = x(2) * x(0);
        v(2) = x(0) * x(1);
    }
    
    void F2(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = x(1) + x(2) * x(1);
        v(1) = x(0) + x(0) * x(2);
        v(2) = x(1) * x(0);
    }
    
    double F3(const mfem::Vector &x) const
    {
        return x(0) * x(1);
    }
};
DIRAC_SOLUTION_REGISTER_CLASS(QuadraticDiracSolution, "quadratic")

class UQuadraticDiracSolution : public DiracSolution
{
public:
    // -- Exact (manufactured) solution
    double U0(const mfem::Vector &x) const
    {
        return x(0) * x(0);
    }
    
    void U1(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = x(1) * x(2);
        v(1) = x(2) * x(0);
        v(2) = x(0) * x(1);
    }
    
    void U2(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = x(2) * x(1);
        v(1) = x(0) * x(2);
        v(2) = x(1) * x(0);
    }
    
    double U3(const mfem::Vector &x) const
    {
        return x(0) * x(1);
    }
    
    // -- Source
    double F0(const mfem::Vector &x) const
    {
        return 0.0;
    }
    
    void F1(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = 2.0 * x(0);
        v(1) = 0.0;
        v(2) = 0.0;
    }
    
    void F2(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = x(1);
        v(1) = x(0);
        v(2) = 0.0;
    }
    
    double F3(const mfem::Vector &x) const
    {
        return 0.0;
    }
    
    // No regularization
    bool regularized() const override { return false; }
};
DIRAC_SOLUTION_REGISTER_CLASS(UQuadraticDiracSolution, "uquadratic")

class SinCosDiracSolution : public DiracSolution
{
public:
    // -- Exact (manufactured) solution
    double U0(const mfem::Vector &x) const
    {
        return std::sin(x(0)) * std::sin(x(1)) * std::sin(x(2));
    }
    
    void U1(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = std::sin(x(1));
        v(1) = std::sin(x(2));
        v(2) = std::sin(x(0));
    }
    
    void U2(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = std::cos(x(2));
        v(1) = std::cos(x(0));
        v(2) = std::cos(x(1));
    }
    
    double U3(const mfem::Vector &x) const
    {
        return std::cos(x(0)) * std::cos(x(1)) * std::cos(x(2));
    }
    
    // -- Source
    double F0(const mfem::Vector &x) const
    {
        return std::sin(x(0)) * std::sin(x(1)) * std::sin(x(2));
    }
    
    void F1(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = std::cos(x(0)) * std::sin(x(1)) * std::sin(x(2));
        v(1) = std::sin(x(0)) * std::cos(x(1)) * std::sin(x(2));
        v(2) = std::sin(x(0)) * std::sin(x(1)) * std::cos(x(2));
    }
    
    void F2(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = 2.0 * std::cos(x(2)) - std::sin(x(0)) * std::cos(x(1)) * std::cos(x(2));
        v(1) = 2.0 * std::cos(x(0)) - std::cos(x(0)) * std::sin(x(1)) * std::cos(x(2));
        v(2) = 2.0 * std::cos(x(1)) - std::cos(x(0)) * std::cos(x(1)) * std::sin(x(2));
    }
    
    double F3(const mfem::Vector &x) const
    {
        return std::cos(x(0)) * std::cos(x(1)) * std::cos(x(2));
    }
};
DIRAC_SOLUTION_REGISTER_CLASS(SinCosDiracSolution, "sincos")

#endif /* DIRAC_SOLUTIONS_HPP */
