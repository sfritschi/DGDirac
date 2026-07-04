import os, sys
import numpy as np
import matplotlib.pyplot as plt

if __name__ == '__main__':
    data_small = np.loadtxt(
        os.path.join('out', 
                     'parameters', 
                     'beam-tet_reg_sincos_P1_T_small.out'),
        skiprows=12
    )
    
    data = np.loadtxt(
        os.path.join('out', 
                     'convergence', 
                     'beam-tet_reg_sincos_P1_T.out'),
        skiprows=9
    )
    
    data_big = np.loadtxt(
        os.path.join('out', 
                     'parameters', 
                     'beam-tet_reg_sincos_P1_T_big.out'),
        skiprows=12
    )
    
    h = data[:,-1]
    l2_err = data[:,0]
    
    plotname = os.path.join('plots', 'parameters', 'parameters.png')
    
    plt.figure()
    plt.title(r"Convergence Comparison for Different $\alpha$ values")
    plt.xlabel(r"mesh diameter $h_{\mathrm{max}}$")
    plt.ylabel(r"$\mathsf{L}^2$ error")
    plt.xlim([0.05, 1.5])
    plt.ylim([0.3e-4, 1.5])
    plt.loglog(h, data_small[:,0], '-', label=r"$\alpha = 0.001$")
    plt.loglog(h, data[:,0], '--', label=r"$\alpha = 1$")
    plt.loglog(h, data_big[:,0], '-', label=r"$\alpha = 1000$")
    plt.grid(True)
    plt.legend(loc='upper left')
    plt.savefig(plotname)
    plt.close()
    
