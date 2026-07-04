#ifndef BOUNDARY_DATA_HPP
#define BOUNDARY_DATA_HPP

#include "mfem.hpp"

#include "factory.hpp"

class HomogeneousDataT : public DiracDataT
{
public:
    // -- Source data
    double F0(const mfem::Vector &x) const
    {
        return 0.0;
    }
    
    void F1(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = v(1) = v(2) = 0.0;
    }
    
    void F2(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = v(1) = v(2) = 0.0;
    }
    
    double F3(const mfem::Vector &x) const
    {
        return 0.0;
    }
    
    // -- Boundary data
    double b0(const mfem::Vector &x) const
    {
        return x(0) * x(0);
    }
    
    void b1(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = -x(1);
        v(1) = x(0);
        v(2) = 0.0;
    }
    
    double b2(const mfem::Vector &x) const
    {
        return x(0) + x(1) + x(2);
    }
};
DIRAC_DATA_T_REGISTER_CLASS(HomogeneousDataT, "thomogeneous")

class HomogeneousDataR : public DiracDataR
{
    // -- Source data
    double F0(const mfem::Vector &x) const
    {
        return x(0) * x(1) * x(2);
    }
    
    void F1(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = x(0);
        v(1) = x(2);
        v(2) = x(1);
    }
    
    void F2(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = x(1);
        v(1) = x(0);
        v(2) = x(2);
    }
    
    double F3(const mfem::Vector &x) const
    {
        return x(0) * x(1) * x(2);
    }
    
    // -- Boundary data
    double a1(const mfem::Vector &x) const
    {
        return 0.0;
    }
    
    void a2(const mfem::Vector &x, mfem::Vector &v) const
    {
        v(0) = 0.0;
        v(1) = 0.0;
        v(2) = 0.0;
    }
    
    double a3(const mfem::Vector &x) const
    {
        return 0.0;
    }
};
DIRAC_DATA_R_REGISTER_CLASS(HomogeneousDataR, "rhomogeneous")

#endif /* BOUNDARY_DATA_HPP */
