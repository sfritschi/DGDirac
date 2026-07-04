#ifndef BILINTEG_CUSTOM_HPP
#define BILINTEG_CUSTOM_HPP

#include "mfem.hpp"

namespace dgdirac
{
    using mfem::BilinearFormIntegrator;
    using mfem::Coefficient;
    using mfem::VectorCoefficient;
    using mfem::Vector;
    using mfem::DenseMatrix;
    using mfem::FiniteElement;
    using mfem::ElementTransformation;
    using mfem::FaceElementTransformations;
    using mfem::IntegrationRule;
    using mfem::IntRules;
    using mfem::IntegrationPoint;
    using mfem::FunctionSpace;
    
    /** Integrator for (Q curl u, v) where u=(u1,...,un) and all ui are in the same
    scalar FE space; v=(v1,...,vn) and all vi are in a (different) scalar FE space.  **/
    class VectorCurlIntegrator : public BilinearFormIntegrator
    {
    protected:
        Coefficient *Q;

#ifndef MFEM_THREAD_SAFE
    private:
        Vector shape;
        DenseMatrix dshape;
        DenseMatrix curlshape;
#endif

    public:
        VectorCurlIntegrator() : Q{NULL} { }
        VectorCurlIntegrator(Coefficient *q_) :  Q{q_} { }
        VectorCurlIntegrator(Coefficient &q) :  Q{&q} { }
        
        virtual void AssembleElementMatrix(const FiniteElement &el,
                                           ElementTransformation &Trans,
                                           DenseMatrix &elmat);
    };

    void VectorCurlIntegrator::AssembleElementMatrix(const FiniteElement &el,
                                                    ElementTransformation &Trans,
                                                    DenseMatrix &elmat)
    {
        const int dim = el.GetDim();
        
        MFEM_VERIFY(dim == 3,
            "VectorCurlIntegrator::AssembleElementMatrix(...): "
            "dimension must be 3");
            
        const int ndof = el.GetDof();
        const int cld = dim*(dim - 1)/2;  // curl dimension == 3

#ifdef MFEM_THREAD_SAFE
        Vector shape;
        DenseMatrix dshape;
        DenseMatrix curlshape;
#endif

        // Note: DenseMatrix is column-major
        dshape.SetSize(ndof,dim);
        curlshape.SetSize(dim*ndof,cld);
    
        elmat.SetSize(dim * ndof, cld * ndof);
        shape.SetSize(ndof);
        elmat = 0.0;

        double c;
        const IntegrationRule *ir = IntRule;

        if (ir == NULL)
        {
            const int order = 2 * el.GetOrder() + Trans.OrderJ();
            ir = &IntRules.Get(el.GetGeomType(), order);
        }

        for (int i = 0; i < ir->GetNPoints(); ++i)
        {
            const IntegrationPoint &ip = ir->IntPoint(i);
            Trans.SetIntPoint(&ip);
            
            el.CalcPhysDShape(Trans, dshape);
            dshape.GradToCurl(curlshape);
                        
            el.CalcPhysShape(Trans, shape);
            c = ip.weight * Trans.Weight();
            if (Q)
            {
                c *= Q->Eval(Trans, ip);
            }
            shape *= c;

            for (int k = 0; k < cld; ++k)
            {
                for (int d = 0; d < dim; ++d) {
                    // Note: Accesses start of d-th trial_dof many 
                    //       components at k-th column
                    const double *curldata = &(curlshape.GetData())[(d + k*dim)*ndof];
                    for (int jj = 0; jj < ndof; ++jj)
                    {
                        for (int ii = 0; ii < ndof; ++ii)
                        {
                            // Note: Minus sign needed for correct sign of elmat
                            elmat(d * ndof + ii, k * ndof + jj) -= 
                                shape(ii) * curldata[jj];
                        }
                    }
                }
            }
        }
    }
    
    /** Integrator for ((VQ . n) u, v) where u belongs to a
    scalar FE space; v also belongs to the same scalar FE space. **/
    class BoundaryDotIntegrator : public BilinearFormIntegrator
    {
        protected:
            VectorCoefficient *VQ;

#ifndef MFEM_THREAD_SAFE
        private:
            Vector shape;
            Vector nor; // outward normal vector
#endif

        public:
            BoundaryDotIntegrator() : VQ{NULL} { }
            BoundaryDotIntegrator(VectorCoefficient *vq_) :  VQ{vq_} { }
            BoundaryDotIntegrator(VectorCoefficient &vq) :  VQ{&vq} { }

            using BilinearFormIntegrator::AssembleFaceMatrix;

            virtual void AssembleFaceMatrix(const FiniteElement &el1,
                                            const FiniteElement &el2,
                                            FaceElementTransformations &Trans,
                                            DenseMatrix &elmat);
    };
    
    void BoundaryDotIntegrator::AssembleFaceMatrix(const FiniteElement &el1,
                                                   const FiniteElement &el2,
                                                   FaceElementTransformations &Trans,
                                                   DenseMatrix &elmat)
    {
        MFEM_VERIFY(Trans.Elem2No < 0,
            "support for interior faces is not implemented");

        const int dim = el1.GetDim();
        const int nd1 = el1.GetDof();

#ifdef MFEM_THREAD_SAFE
        Vector shape;
        Vector nor;
#endif
        shape.SetSize(nd1);
        nor.SetSize(dim);
        elmat.SetSize(nd1);
        elmat = 0.0;
        
        const IntegrationRule *ir = IntRule;
        if (ir == NULL)
        {
            const int order = 2 * el1.GetOrder();
            ir = &IntRules.Get(Trans.GetGeometryType(), order);
        }

        double w;
        for (int i = 0; i < ir->GetNPoints(); ++i)
        {
            const IntegrationPoint &ip = ir->IntPoint(i);

            // Set the integration point in the face and the neighboring element
            Trans.SetAllIntPoints(&ip);

            // Access the neighboring element's integration point
            const IntegrationPoint &eip = Trans.GetElement1IntPoint();
            el1.CalcShape(eip, shape);
            
            w = ip.weight;
            if (VQ)
            {
                // Evaluate outward normal vector on face
                if (dim == 1)
                {
                    nor(0) = 2.0 * eip.x - 1.0;
                }
                else
                {
                    CalcOrtho(Trans.Jacobian(), nor);
                }
                
                Vector V (dim);
                VQ->Eval(V, Trans, ip);
                // Note: nor already contains Trans.Weight()
                w *= V * nor; // dot product
            }
            else
            {
                w *= Trans.Weight();
            }
            
            AddMult_a_VVt(w, shape, elmat);
        }
    }
    
    /** Integrator for (Q (u.n), v.n) where u=(u1,...,un) and all ui are in the same
    scalar FE space; v=(v1,...,vn) and all vi are in a (different) scalar FE space. **/
    class BoundaryDotDotIntegrator : public BilinearFormIntegrator
    {
        protected:
            Coefficient *Q;

#ifndef MFEM_THREAD_SAFE
        private:
            Vector shape;
            Vector nor; // outward normal vector
#endif

        public:
            BoundaryDotDotIntegrator() : Q{NULL} { }
            BoundaryDotDotIntegrator(Coefficient *q_) :  Q{q_} { }
            BoundaryDotDotIntegrator(Coefficient &q) :  Q{&q} { }

            using BilinearFormIntegrator::AssembleFaceMatrix;

            virtual void AssembleFaceMatrix(const FiniteElement &el1,
                                            const FiniteElement &el2,
                                            FaceElementTransformations &Trans,
                                            DenseMatrix &elmat);
    };
    
    void BoundaryDotDotIntegrator::AssembleFaceMatrix(const FiniteElement &el1,
                                                      const FiniteElement &el2,
                                                      FaceElementTransformations &Trans,
                                                      DenseMatrix &elmat)
    {
        MFEM_VERIFY(Trans.Elem2No < 0,
            "support for interior faces is not implemented");
        
        const int dim = el1.GetDim();
        const int nd1 = el1.GetDof();

#ifdef MFEM_THREAD_SAFE
        Vector shape;
        Vector nor;
#endif

        shape.SetSize(nd1);
        nor.SetSize(dim);
        elmat.SetSize(dim * nd1);
        elmat = 0.0;
        
        const IntegrationRule *ir = IntRule;

        if (ir == NULL)
        {
            // Note: Not sure if Trans.OrderJ() is necessary here...
            const int order = 2 * el1.GetOrder() + Trans.OrderJ();
            ir = &IntRules.Get(Trans.GetGeometryType(), order);
        }
        
        double w;
        for (int i = 0; i < ir->GetNPoints(); ++i)
        {
            const IntegrationPoint &ip = ir->IntPoint(i);
            Trans.SetAllIntPoints(&ip);
            
            // Get integration point on boundary face of element 
            const IntegrationPoint &eip = Trans.GetElement1IntPoint();
            el1.CalcShape(eip, shape);

            // Note: nor already contains Trans.Weight() -> divide to cancel
            //       out double occurrence
            w = ip.weight / Trans.Weight();
            if (Q)
            {
                w *= Q->Eval(Trans, ip);
            }
            
            // Evaluate outward normal vector on face
            if (dim == 1)
            {
                nor(0) = 2.0 * eip.x - 1.0;
            }
            else
            {
                CalcOrtho(Trans.Jacobian(), nor);
            }
            
            for (int k = 0; k < dim; ++k) 
            {
                for (int d = 0; d < dim; ++d)
                {
                    const double fac = w * nor(d) * nor(k);
                    
                    for (int jj = 0; jj < nd1; ++jj)
                    {
                        for (int ii = 0; ii < nd1; ++ii)
                        {
                            elmat(d * nd1 + ii, k * nd1 + jj) +=
                                fac * shape(ii) * shape(jj);
                        }
                    }
                }
            }
        }
    }
    
    /** Integrator for (Q (u x n), v) where u=(u1,...,un) and all ui are in the same
    scalar FE space; v=(v1,...,vn) and all vi are in the same scalar FE space. **/
    class BoundaryCrossIntegrator : public BilinearFormIntegrator
    {
        protected:
            Coefficient *Q;

#ifndef MFEM_THREAD_SAFE
        private:
            Vector shape;
            Vector nor; // outward normal vector
#endif

        public:
            BoundaryCrossIntegrator() : Q{NULL} { }
            BoundaryCrossIntegrator(Coefficient *q_) :  Q{q_} { }
            BoundaryCrossIntegrator(Coefficient &q) :  Q{&q} { }

            using BilinearFormIntegrator::AssembleFaceMatrix;

            virtual void AssembleFaceMatrix(const FiniteElement &el1,
                                            const FiniteElement &el2,
                                            FaceElementTransformations &Trans,
                                            DenseMatrix &elmat);
    };
    
    void BoundaryCrossIntegrator::AssembleFaceMatrix(const FiniteElement &el1,
                                                    const FiniteElement &el2,
                                                    FaceElementTransformations &Trans,
                                                    DenseMatrix &elmat)
    {
        MFEM_VERIFY(Trans.Elem2No < 0, 
            "support for interior faces is not implemented");
        
        const int dim = el1.GetDim();
        const int nd1 = el1.GetDof();
        
        MFEM_VERIFY(dim == 3, "expected 3D space");
        
#ifdef MFEM_THREAD_SAFE
        Vector shape;
        Vector nor;
#endif
        
        shape.SetSize(nd1);
        nor.SetSize(dim);
        elmat.SetSize(dim * nd1);
        elmat = 0.0;
        
        const IntegrationRule *ir = IntRule;
        
        if (ir == NULL)
        {
            // Note: Not sure if Trans.OrderJ() is necessary here...
            const int order = 2 * el1.GetOrder() + Trans.OrderJ();
            ir = &IntRules.Get(Trans.GetGeometryType(), order);
        }
        
        double w;
        for (int i = 0; i < ir->GetNPoints(); ++i)
        {
            const IntegrationPoint &ip = ir->IntPoint(i);
            Trans.SetAllIntPoints(&ip);
            
            // Get integration point on boundary face of element 
            const IntegrationPoint &eip = Trans.GetElement1IntPoint();
            el1.CalcShape(eip, shape);
            
            // Note: nor already contains Trans.Weight()
            w = ip.weight;
            if (Q)
            {
                w *= Q->Eval(Trans, ip);
            }
            
            // Evaluate outward normal vector on face
            CalcOrtho(Trans.Jacobian(), nor);
            
            const DenseMatrix curl ({
                {0.0, nor(2), -nor(1)},
                {-nor(2), 0.0, nor(0)},
                {nor(1), -nor(0), 0.0}
            });
            
            for (int k = 0; k < dim; ++k)
            {
                for (int d = 0; d < dim; ++d)
                {
                    if (k == d) { continue; } // skip 0 blocks on diagonal
                    
                    const double fac = w * curl(d, k);
                    for (int jj = 0; jj < nd1; ++jj) 
                    {
                        for (int ii = 0; ii < nd1; ++ii)
                        {
                            elmat(d * nd1 + ii, k * nd1 + jj) += 
                                fac * shape(ii) * shape(jj);
                        }
                    }
                }
            }
        }
    }
    
    /** Integrator for (Q (n x (u x n)), v) where u=(u1,...,un) and all ui are in the same
    scalar FE space; v=(v1,...,vn) and all vi are in a (different) scalar FE space. **/
    class BoundaryCrossCrossIntegrator : public BilinearFormIntegrator
    {
        protected:
            Coefficient *Q;

#ifndef MFEM_THREAD_SAFE
        private:
            Vector shape;
            Vector nor; // outward normal vector
#endif

        public:
            BoundaryCrossCrossIntegrator() : Q{NULL} { }
            BoundaryCrossCrossIntegrator(Coefficient *q_) :  Q{q_} { }
            BoundaryCrossCrossIntegrator(Coefficient &q) :  Q{&q} { }

            using BilinearFormIntegrator::AssembleFaceMatrix;

            virtual void AssembleFaceMatrix(const FiniteElement &el1,
                                            const FiniteElement &el2,
                                            FaceElementTransformations &Trans,
                                            DenseMatrix &elmat);
    };
    
    void BoundaryCrossCrossIntegrator::AssembleFaceMatrix(const FiniteElement &el1,
                                                          const FiniteElement &el2,
                                                          FaceElementTransformations &Trans,
                                                          DenseMatrix &elmat)
    {
        MFEM_VERIFY(Trans.Elem2No < 0,
            "support for interior faces is not implemented");
        
        const int dim = el1.GetDim();
        const int nd1 = el1.GetDof();

#ifdef MFEM_THREAD_SAFE
        Vector shape;
        Vector nor;
#endif

        shape.SetSize(nd1);
        nor.SetSize(dim);
        elmat.SetSize(dim * nd1);
        elmat = 0.0;
        
        const IntegrationRule *ir = IntRule;

        if (ir == NULL)
        {
            // Note: Not sure if Trans.OrderJ() is necessary here...
            const int order = 2 * el1.GetOrder() + Trans.OrderJ();
            ir = &IntRules.Get(Trans.GetGeometryType(), order);
        }
        
        double w, c;
        for (int i = 0; i < ir->GetNPoints(); ++i)
        {
            const IntegrationPoint &ip = ir->IntPoint(i);
            Trans.SetAllIntPoints(&ip);
            
            // Get integration point on boundary face of element 
            const IntegrationPoint &eip = Trans.GetElement1IntPoint();
            el1.CalcShape(eip, shape);

            const double det = Trans.Weight();
            c = ip.weight * det;
            // Note: nor already contains Trans.Weight() -> divide to cancel
            //       out double occurrence
            w = ip.weight / det;
            if (Q)
            {
                const double q = Q->Eval(Trans, ip);
                w *= q;
                c *= q;
            }
            
            // Evaluate outward normal vector on face
            if (dim == 1)
            {
                nor(0) = 2.0 * eip.x - 1.0;
            }
            else
            {
                CalcOrtho(Trans.Jacobian(), nor);
            }
                        
            for (int k = 0; k < dim; ++k) 
            {
                for (int d = 0; d < dim; ++d)
                {
                    // Correction of 1 - n_k^2 for diagonal blocks only
                    // Note: Need slightly different weights for the two values
                    const double fac = c * static_cast<double>(k == d) -
                        w * nor(d) * nor(k);
                    
                    for (int jj = 0; jj < nd1; ++jj)
                    {
                        for (int ii = 0; ii < nd1; ++ii)
                        {
                            elmat(d * nd1 + ii, k * nd1 + jj) +=
                                fac * shape(ii) * shape(jj);
                        }
                    }
                }
            }
        }
    }
    
    /** Integrator for (Q [u], [v]) where u=(u1,...,un) and all ui are in the same
    scalar FE (DG) space; v=(v1,...,vn) and all vi are in a scalar FE (DG) space.
    Finally, [u] = u^1 - u^2 represents the difference of the shape function
    across the (interior) interface. **/
    class DGTraceDiffIntegrator : public BilinearFormIntegrator
    {
        protected:
            Coefficient *Q;

        private:
            int vdim;
#ifndef MFEM_THREAD_SAFE
            Vector shape1, shape2;
#endif

        public:
            DGTraceDiffIntegrator(int vdim_ = -1) : Q{NULL}, vdim{vdim_} { }
            DGTraceDiffIntegrator(Coefficient *q_, int vdim_ = -1) :  Q{q_}, vdim{vdim_} { }
            DGTraceDiffIntegrator(Coefficient &q, int vdim_ = -1) :  Q{&q}, vdim{vdim_} { }

            using BilinearFormIntegrator::AssembleFaceMatrix;

            virtual void AssembleFaceMatrix(const FiniteElement &el1,
                                            const FiniteElement &el2,
                                            FaceElementTransformations &Trans,
                                            DenseMatrix &elmat);
            int GetVDim() const { return vdim; }
            void SetVDim(int vdim_) { vdim = vdim_; }
    };
    
    void DGTraceDiffIntegrator::AssembleFaceMatrix(const FiniteElement &el1,
                                                   const FiniteElement &el2,
                                                   FaceElementTransformations &Trans,
                                                   DenseMatrix &elmat)
    {
        MFEM_VERIFY(Trans.Elem2No >= 0, "only supports interior faces");
        
        // Dimension of reference space if vdim not set
        const int dim = (vdim == -1) ? el1.GetDim() : vdim;
        const int nd1 = el1.GetDof();
        const int nd2 = el2.GetDof();
        const int nd  = nd1 + nd2;
        
#ifdef MFEM_THREAD_SAFE
        Vector shape1, shape2;
#endif

        shape1.SetSize(nd1);
        shape2.SetSize(nd2);
        elmat.SetSize(dim * nd);
        elmat = 0.0;
        
        const IntegrationRule *ir = IntRule;
        if (ir == NULL)
        {
            int order = (std::min(Trans.Elem1->OrderW(), Trans.Elem2->OrderW()) +
                            2*std::max(el1.GetOrder(), el2.GetOrder()));
        
            if (el1.Space() == FunctionSpace::Pk)
            {
                ++order;
            }
            ir = &IntRules.Get(Trans.GetGeometryType(), order);
        }

        for (int i = 0; i < ir->GetNPoints(); ++i)
        {
            const IntegrationPoint &ip = ir->IntPoint(i);
        
            // Set the integration point in the face and the neighboring elements
            Trans.SetAllIntPoints(&ip);
        
            // Access the neighboring elements' integration points
            // Note: eip2 will only contain valid data if Elem2 exists
            const IntegrationPoint &eip1 = Trans.GetElement1IntPoint();
            const IntegrationPoint &eip2 = Trans.GetElement2IntPoint();
        
            el1.CalcShape(eip1, shape1);
            el2.CalcShape(eip2, shape2);
            
            double w = ip.weight * Trans.Weight();
            if (Q)
            {
                w *= Q->Eval(Trans, ip);
            }
            
            int ibeg, jbeg;
            for (int d = 0; d < dim; ++d)
            {
                // Block (1, 1)
                ibeg = jbeg = d * nd1;
                for (int jj = 0; jj < nd1; ++jj) 
                {
                    for (int ii = 0; ii < nd1; ++ii)
                    {
                        elmat(ii + ibeg, jj + jbeg) += w * shape1(ii) * shape1(jj);
                    }
                }
                // Block (1, 2)
                ibeg = d * nd1;
                jbeg = dim * nd1 + d * nd2;
                for (int jj = 0; jj < nd2; ++jj) 
                {
                    for (int ii = 0; ii < nd1; ++ii)
                    {
                        elmat(ii + ibeg, jj + jbeg) -= w * shape1(ii) * shape2(jj);
                    }
                }
                // Block (2, 1)
                ibeg = dim * nd1 + d * nd2;
                jbeg = d * nd1;
                for (int jj = 0; jj < nd1; ++jj) 
                {
                    for (int ii = 0; ii < nd2; ++ii)
                    {
                        elmat(ii + ibeg, jj + jbeg) -= w * shape2(ii) * shape1(jj);
                    }
                }
                // Block (2, 2)
                ibeg = jbeg = dim * nd1 + d * nd2;
                for (int jj = 0; jj < nd2; ++jj) 
                {
                    for (int ii = 0; ii < nd2; ++ii)
                    {
                        elmat(ii + ibeg, jj + jbeg) += w * shape2(ii) * shape2(jj);
                    }
                }
            }
        }
    }
    
    /** Integrator for (Q [u] x n^1, {v}) where u=(u1,...,un) and all ui are in the same
    scalar FE (DG) space; v=(v1,...,vn) and all vi are in a scalar FE (DG) space.
    Finally, [u] = u^1 - u^2 represents the difference of the shape function
    across the (interior) interface, while {v} = 1/2*(v^1 + v^2) is the average. **/
    class DGTraceCrossIntegrator : public BilinearFormIntegrator
    {
        protected:
            Coefficient *Q;

#ifndef MFEM_THREAD_SAFE
        private:
            Vector shape1, shape2;
            Vector nor; // outward normal to Elem1
#endif

        public:
            DGTraceCrossIntegrator() : Q{NULL} { }
            DGTraceCrossIntegrator(Coefficient *q_) :  Q{q_} { }
            DGTraceCrossIntegrator(Coefficient &q) :  Q{&q} { }

            using BilinearFormIntegrator::AssembleFaceMatrix;

            virtual void AssembleFaceMatrix(const FiniteElement &el1,
                                            const FiniteElement &el2,
                                            FaceElementTransformations &Trans,
                                            DenseMatrix &elmat);
    };
    
    void DGTraceCrossIntegrator::AssembleFaceMatrix(const FiniteElement &el1,
                                                    const FiniteElement &el2,
                                                    FaceElementTransformations &Trans,
                                                    DenseMatrix &elmat)
    {
        MFEM_VERIFY(Trans.Elem2No >= 0, "only supports interior faces");
        
        const int dim = el1.GetDim();
        
        MFEM_VERIFY(dim == 3, "expected 3D space");
        
        const int nd1 = el1.GetDof();
        const int nd2 = el2.GetDof();
        const int nd  = nd1 + nd2;
        
#ifdef MFEM_THREAD_SAFE
        Vector shape1, shape2;
        Vector nor;
#endif

        shape1.SetSize(nd1);
        shape2.SetSize(nd2);
        nor.SetSize(dim);
        elmat.SetSize(dim * nd);
        elmat = 0.0;
        
        const IntegrationRule *ir = IntRule;
        if (ir == NULL)
        {
            int order = (std::min(Trans.Elem1->OrderW(), Trans.Elem2->OrderW()) +
                            2*std::max(el1.GetOrder(), el2.GetOrder()));
        
            if (el1.Space() == FunctionSpace::Pk)
            {
                ++order;
            }
            ir = &IntRules.Get(Trans.GetGeometryType(), order);
        }

        for (int i = 0; i < ir->GetNPoints(); ++i)
        {
            const IntegrationPoint &ip = ir->IntPoint(i);
        
            // Set the integration point in the face and the neighboring elements
            Trans.SetAllIntPoints(&ip);
        
            // Access the neighboring elements' integration points
            // Note: eip2 will only contain valid data if Elem2 exists
            const IntegrationPoint &eip1 = Trans.GetElement1IntPoint();
            const IntegrationPoint &eip2 = Trans.GetElement2IntPoint();
        
            el1.CalcShape(eip1, shape1);
            el2.CalcShape(eip2, shape2);
            
            // Note: nor already contains Trans.Weight()
            double w = ip.weight;
            if (Q)
            {
                w *= Q->Eval(Trans, ip);
            }
            
            // Evaluate outward normal vector on face
            CalcOrtho(Trans.Jacobian(), nor);
            
            const DenseMatrix curl ({
                {0.0, nor(2), -nor(1)},
                {-nor(2), 0.0, nor(0)},
                {nor(1), -nor(0), 0.0}
            });
            
            int ibeg, jbeg;
            for (int k = 0; k < dim; ++k)
            {
                for (int d = 0; d < dim; ++d)
                {
                    if (k == d) { continue; } // skip 0 blocks on diagonal
                    
                    // Note: Factor of 0.5 from {v} = 1/2 * (v^1 + v^2)
                    const double fac = 0.5 * w * curl(d, k);
                    // Block (1, 1)
                    ibeg = d * nd1;
                    jbeg = k * nd1;
                    for (int jj = 0; jj < nd1; ++jj) 
                    {
                        for (int ii = 0; ii < nd1; ++ii)
                        {
                            elmat(ii + ibeg, jj + jbeg) += fac * shape1(ii) * shape1(jj);
                        }
                    }
                    // Block (1, 2)
                    ibeg = d * nd1;
                    jbeg = dim * nd1 + k * nd2;
                    for (int jj = 0; jj < nd2; ++jj) 
                    {
                        for (int ii = 0; ii < nd1; ++ii)
                        {
                            elmat(ii + ibeg, jj + jbeg) -= fac * shape1(ii) * shape2(jj);
                        }
                    }
                    // Block (2, 1)
                    ibeg = dim * nd1 + d * nd2;
                    jbeg = k * nd1;
                    for (int jj = 0; jj < nd1; ++jj) 
                    {
                        for (int ii = 0; ii < nd2; ++ii)
                        {
                            elmat(ii + ibeg, jj + jbeg) += fac * shape2(ii) * shape1(jj);
                        }
                    }
                    // Block (2, 2)
                    ibeg = dim * nd1 + d * nd2;
                    jbeg = dim * nd1 + k * nd2;
                    for (int jj = 0; jj < nd2; ++jj) 
                    {
                        for (int ii = 0; ii < nd2; ++ii)
                        {
                            elmat(ii + ibeg, jj + jbeg) -= fac * shape2(ii) * shape2(jj);
                        }
                    }
                }
            }
        }
    }
} /* namespace dgdirac */

#endif /* BILINTEG_CUSTOM_HPP */
