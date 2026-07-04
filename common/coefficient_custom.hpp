#ifndef COEFFICIENT_CUSTOM_HPP
#define COEFFICIENT_CUSTOM_HPP

#include "mfem.hpp"

// Note: Custom coefficients are defined ONLY for boundary faces
//       (e.g. BdrFaceIntegrator's for LinearForm). This is because
//       they require the Jacobian from derived FaceElementTransformations
//       class, to compute the unit normal vector.

namespace dgdirac
{
    using mfem::Coefficient;
    using mfem::VectorCoefficient;
    using mfem::Vector;
    using mfem::ElementTransformation;
    using mfem::IntegrationPoint;
    
    /** Coefficient that evaluates to the scalar (f . n) where n is
    the outward unit normal vector for a given boundary face, 
    and f is a vector field whose dimension matches the space dimension. **/
    class NormalTraceFunctionCoefficient : public Coefficient
    {
    protected:
        std::function<void(const Vector &, Vector &)> Function;
        std::function<void(const Vector &, double, Vector &)> TDFunction;
        Coefficient *Q;
        
    public:
        /// Define a time-independent coefficient from a std function
        /** \param F time-independent std::function */
        NormalTraceFunctionCoefficient(std::function<void(const Vector &, Vector &)> F,
            Coefficient *q = nullptr)
            : Function(std::move(F)), Q(q)
        { }
        
        /// Define a time-dependent coefficient from a std function
        /** \param TDF time-dependent function */
        NormalTraceFunctionCoefficient(std::function<void(const Vector &, double, Vector &)> TDF,
            Coefficient *q = nullptr)
            : TDFunction(std::move(TDF)), Q(q)
        { }
        
        /// Evaluate the coefficient at @a ip.
        virtual double Eval(ElementTransformation &T,
                            const IntegrationPoint &ip);
    };
    
    double NormalTraceFunctionCoefficient::Eval(ElementTransformation &T,
                                                const IntegrationPoint &ip)
    {
        const int dim = T.GetSpaceDim();
        MFEM_VERIFY(dim == 3, "expected 3D space");
        
        Vector transip (dim);
        T.Transform(ip, transip);
        
        Vector v (dim);
        if (Function)
        {
            Function(transip, v);
        }
        else
        {
            TDFunction(transip, GetTime(), v);
        }
        
        Vector nor (dim);
        // Note: nor is multiplied by T.Weight()
        CalcOrtho(T.Jacobian(), nor);
        double w = 1.0 / T.Weight();  // normalization
        if (Q)
        {
            w *= Q->Eval(T, ip, GetTime());
        }
        
        return (v * nor) * w; // dot product with unit normal
    }
    
    /** Coefficient that evaluates to the vector (f x n), where n
    is the outward unit normal to a boundary face, and f is a 3D
    vector field. **/
    class TangentTraceFunctionCoefficient : public VectorCoefficient
    {
    private:
        std::function<void(const Vector &, Vector &)> Function;
        std::function<void(const Vector &, double, Vector &)> TDFunction;
        Coefficient *Q;
    
    public:
        /// Define a time-independent vector coefficient from a std function
        /** \param dim - the size of the vector
            \param F - time-independent function
            \param q - optional scalar Coefficient to scale the vector coefficient */
        TangentTraceFunctionCoefficient(int dim,
                                        std::function<void(const Vector &, Vector &)> F,
                                        Coefficient *q = nullptr)
            : VectorCoefficient(dim), Function(std::move(F)), Q(q)
        { }
        
        /// Define a time-dependent vector coefficient from a std function
        /** \param dim - the size of the vector
            \param TDF - time-dependent function
            \param q - optional scalar Coefficient to scale the vector coefficient */
        TangentTraceFunctionCoefficient(int dim,
                                        std::function<void(const Vector &, double, Vector &)> TDF,
                                        Coefficient *q = nullptr)
            : VectorCoefficient(dim), TDFunction(std::move(TDF)), Q(q)
        { }
        
        using VectorCoefficient::Eval;
        /// Evaluate the vector coefficient at @a ip.
        virtual void Eval(Vector &V, ElementTransformation &T,
                          const IntegrationPoint &ip);
    };
    
    void TangentTraceFunctionCoefficient::Eval(Vector &V, 
                                               ElementTransformation &T,
                                               const IntegrationPoint &ip)
    {
        MFEM_VERIFY(vdim == 3, "expected 3D vector dimension");
        
        Vector transip (vdim);
        T.Transform(ip, transip);
        
        Vector v (vdim);
        if (Function)
        {
            Function(transip, v);
        }
        else
        {
            TDFunction(transip, GetTime(), v);
        }
        
        Vector nor (vdim);
        // Note: nor is multiplied by T.Weight()
        CalcOrtho(T.Jacobian(), nor);        
        nor /= T.Weight();  // normalization
        
        V.SetSize(vdim);
        // Compute cross product v x n
        V(0) = v(1) * nor(2) - v(2) * nor(1);
        V(1) = v(2) * nor(0) - v(0) * nor(2);
        V(2) = v(0) * nor(1) - v(1) * nor(0);
        
        if (Q)
        {
            V *= Q->Eval(T, ip, GetTime());
        }
    }
}  /* namespace dgdirac */

#endif /* COEFFICIENT_CUSTOM_HPP */
