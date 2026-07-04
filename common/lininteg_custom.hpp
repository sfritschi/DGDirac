#ifndef LININTEG_CUSTOM_HPP
#define LININTEG_CUSTOM_HPP

#include "mfem.hpp"

namespace dgdirac
{
    using mfem::LinearFormIntegrator;
    using mfem::Coefficient;
    using mfem::VectorCoefficient;
    using mfem::Vector;
    using mfem::FiniteElement;
    using mfem::ElementTransformation;
    using mfem::FaceElementTransformations;
    using mfem::IntegrationRule;
    using mfem::IntRules;
    using mfem::IntegrationPoint;
    
    /**Integrator for sign * (n x f, v) where v=(v1,...,vn) and all 
     * vi are in the same scalar FE space, while f is a VectorCoefficient.**/
    class VectorBoundaryTangentLFIntegrator : public LinearFormIntegrator
    {
        private:
            double sign;
            VectorCoefficient &F;
            Vector shape, nor;

        public:
            VectorBoundaryTangentLFIntegrator(VectorCoefficient &f, double s = 1.0,
                                  const IntegrationRule *ir = NULL)
                : LinearFormIntegrator(ir), sign(s), F(f) { }

            virtual void AssembleRHSElementVect(const FiniteElement &el,
                                                ElementTransformation &Tr,
                                                Vector &elvect);
            virtual void AssembleRHSElementVect(const FiniteElement &el,
                                                FaceElementTransformations &Tr,
                                                Vector &elvect);

            using LinearFormIntegrator::AssembleRHSElementVect;
    };
    
    void VectorBoundaryTangentLFIntegrator::AssembleRHSElementVect(
        const FiniteElement &el, ElementTransformation &Tr, Vector &elvect)
    {
        throw std::runtime_error("Not implemented for interior of domain");
    }
    
    void VectorBoundaryTangentLFIntegrator::AssembleRHSElementVect(
        const FiniteElement &el, FaceElementTransformations &Tr, Vector &elvect)
    {
        const int dim = el.GetDim();
        const int ndof = el.GetDof();
        
        MFEM_VERIFY(Tr.Elem2No < 0, 
            "support for interior faces is not implemented");
        
        MFEM_VERIFY(dim == 3 && dim == F.GetVDim(), 
            "VectorBoundaryTangentLFIntegrator::AssembleRHSElementVect(...):"
            " Expected dimensions to equal 3");
        
        shape.SetSize(ndof);
        nor.SetSize(dim);
        elvect.SetSize(dim*ndof);
        elvect = 0.0;
        
        const IntegrationRule *ir = IntRule;
        if (ir == NULL)
        {
            ir = &IntRules.Get(Tr.GetGeometryType(), 2 * el.GetOrder() + 1);
        }
        
        Vector f_loc (dim), f_cross (dim);
        for (int i = 0; i < ir->GetNPoints(); ++i)
        {
            const IntegrationPoint &ip = ir->IntPoint(i);
            // Set the integration point in the face
            Tr.SetAllIntPoints(&ip);
            // Note: nor already contains Trans.Weight() 
            CalcOrtho(Tr.Jacobian(), nor);
            nor *= sign * ip.weight;
            
            const IntegrationPoint &eip = Tr.GetElement1IntPoint();
            el.CalcShape(eip, shape);
            
            F.Eval(f_loc, Tr, ip);
            // Compute cross product n x f_loc and store result in f_cross
            f_cross(0) = nor(1) * f_loc(2) - nor(2) * f_loc(1);
            f_cross(1) = nor(2) * f_loc(0) - nor(0) * f_loc(2);
            f_cross(2) = nor(0) * f_loc(1) - nor(1) * f_loc(0);
            
            for (int k = 0; k < dim; ++k)
            {
                for (int j = 0; j < ndof; ++j)
                {
                    elvect(ndof*k + j) += f_cross(k) * shape(j);
                }
            }
        }
    }
    
    /** \f$ sign * (f, v \cdot n)_{\partial\Omega} \f$ for vector test function
    v=(v1,...,vn) where all vi are in the same scalar FE space and f is a
    scalar function. */
    class VectorBoundaryCustomFluxLFIntegrator : public LinearFormIntegrator
    {
    private:
        double sign;
        Coefficient &F;
        Vector shape, nor;
    
    public:
        VectorBoundaryCustomFluxLFIntegrator(Coefficient &f, double s = 1.0,
                                             const IntegrationRule *ir = NULL)
            : LinearFormIntegrator(ir), sign(s), F(f) { }
    
        virtual void AssembleRHSElementVect(const FiniteElement &el,
                                            ElementTransformation &Tr,
                                            Vector &elvect);
        // Now also with support for DG FE spaces
        virtual void AssembleRHSElementVect(const FiniteElement &el,
                                            FaceElementTransformations &Tr,
                                            Vector &elvect);
                                            
        using LinearFormIntegrator::AssembleRHSElementVect;
    };
    
    void VectorBoundaryCustomFluxLFIntegrator::AssembleRHSElementVect(
        const FiniteElement &el, ElementTransformation &Tr, Vector &elvect)
    {
        throw std::runtime_error("Not implemented for interior of domain");
    }
    
    void VectorBoundaryCustomFluxLFIntegrator::AssembleRHSElementVect(
        const FiniteElement &el, FaceElementTransformations &Tr, Vector &elvect)
    {
        const int dim = el.GetDim();
        const int ndof = el.GetDof();

        MFEM_VERIFY(Tr.Elem2No < 0, 
            "support for interior faces is not implemented");
        
        shape.SetSize(ndof);
        nor.SetSize(dim);
        elvect.SetSize(dim*ndof);
        elvect = 0.0;
        
        const IntegrationRule *ir = IntRule;
        if (ir == NULL)
        {
            ir = &IntRules.Get(Tr.GetGeometryType(), 2 * el.GetOrder() + 1);
        }

        for (int i = 0; i < ir->GetNPoints(); i++)
        {
            const IntegrationPoint &ip = ir->IntPoint(i);
            // Set the integration point in the face
            Tr.SetAllIntPoints(&ip);
            // Note: nor already contains Trans.Weight() 
            CalcOrtho(Tr.Jacobian(), nor);
            
            const IntegrationPoint &eip = Tr.GetElement1IntPoint();
            el.CalcShape(eip, shape);
            
            nor *= sign * ip.weight * F.Eval(Tr, ip);
            for (int k = 0; k < dim; ++k)
            {
                for (int j = 0; j < ndof; ++j)
                {
                    elvect(ndof*k + j) += nor(k) * shape(j);
                }
            }
        }
    }
} /* namespace dgdirac */

#endif /* LININTEG_CUSTOM_HPP */
