#ifndef DIRAC_FACTORY_HPP
#define DIRAC_FACTORY_HPP

#include <map>
#include <iostream>
#include <stdexcept>
#include <string>

// Utility class for creating DiracSolution and DiracDataX at runtime.
// This approach is based on NoriObjectFactory code from
// https://github.com/wjakob/nori/blob/master/include/nori/object.h
template <class Data> 
class DiracFactory
{
public:
    typedef std::function<Data *()> Constructor;
    
    static void registerClass(const std::string &name, const Constructor &constructor)
    {
        if (!m_constructors)
            m_constructors = new std::map<std::string, Constructor>;
        (*m_constructors)[name] = constructor;
    }
    
    static bool checkRegistered(const std::string &name)
    {
        if (!m_constructors) return false;
        return m_constructors->find(name) != m_constructors->end();
    }
    
    static Data *createInstance(const std::string &name)
    {
        if (!m_constructors)
            throw std::runtime_error("Uninitialized constructor map");
        
        const auto constructor = m_constructors->find(name);
        if (constructor == m_constructors->end())
            throw std::runtime_error("Constructor is not registered");
        
        return constructor->second();
    }
    
    static void printRegisteredClasses(std::ostream &os)
    {
        if (m_constructors)
        {
            os << "Registered classes:\n";
            for (const auto v : *m_constructors)
            {
                os << v.first << '\n';
            }
        }
    }
    
    ~DiracFactory()
    {
        if (m_constructors) delete m_constructors;
    }

private:
    static std::map<std::string, Constructor> *m_constructors;
};

// Specialization for m_constructors
template<>
std::map<std::string, DiracFactory<DiracSolution>::Constructor> 
    *DiracFactory<DiracSolution>::m_constructors = nullptr;
template<>
std::map<std::string, DiracFactory<DiracDataT>::Constructor> 
    *DiracFactory<DiracDataT>::m_constructors = nullptr;
template<>
std::map<std::string, DiracFactory<DiracDataR>::Constructor> 
    *DiracFactory<DiracDataR>::m_constructors = nullptr;
    
// Macros for registering new dirac solution/boundary data
#define DIRAC_SOLUTION_REGISTER_CLASS(cls, name) \
    cls *cls ##_create() { \
        return new cls; \
    } \
    static struct cls ##_{ \
        cls ##_() { \
            DiracFactory<DiracSolution>::registerClass(name, cls ##_create); \
        } \
    } cls ##__DIRAC_;

#define DIRAC_DATA_T_REGISTER_CLASS(cls, name) \
    cls *cls ##_create() { \
        return new cls; \
    } \
    static struct cls ##_{ \
        cls ##_() { \
            DiracFactory<DiracDataT>::registerClass(name, cls ##_create); \
        } \
    } cls ##__DIRAC_;

#define DIRAC_DATA_R_REGISTER_CLASS(cls, name) \
    cls *cls ##_create() { \
        return new cls; \
    } \
    static struct cls ##_{ \
        cls ##_() { \
            DiracFactory<DiracDataR>::registerClass(name, cls ##_create); \
        } \
    } cls ##__DIRAC_;

#endif /* DIRAC_FACTORY_HPP */
