import sys, os
import numpy as np
import matplotlib.pyplot as plt

if __name__ == '__main__':
    if (len(sys.argv) != 2):
        print("Usage: python3 {} <*.out>".format(sys.argv[0]))
        exit(0)
    
    filename = sys.argv[1]
    data = np.loadtxt(filename)
    
    assert data.shape[1] >= 2
    
    # Compute strong scaling as S_p = T_1 / T_p
    data[:,1:] = data[0,1:] / data[:,1:]
    # Compute mean and stddev of speedups
    mean = np.mean(data[:,1:], axis=1)
    stddev = np.std(data[:,1:], axis=1)
    data[:,1] = mean
        
    plotname = os.path.basename(filename)
    plotname = plotname.split('.')[0] + '.png'
    plotname = os.path.join('plots', 'speedup', plotname)
    
    plt.figure()
    plt.title('DG Dirac Strong Scaling')
    plt.xlabel('#Processes')
    plt.ylabel('Speedup')
    plt.xticks([1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24])
    plt.yticks([1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24])
    plt.plot(data[:,0], data[:,0], '--', color='#ff7f0e', label='ideal')
    plt.plot(data[:,0], data[:,1], '-o', color='#1f77b4', label='measured', markersize=4)
    plt.errorbar(data[:,0], data[:,1], yerr=stddev)
    plt.legend()
    plt.grid(True)
    plt.savefig(plotname)
    plt.close()
