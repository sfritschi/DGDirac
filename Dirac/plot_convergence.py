import os, sys
import numpy as np
import matplotlib.pyplot as plt

if __name__ == '__main__':
    if (len(sys.argv) != 2):
        print("Usage: python3 {} <*.out>".format(sys.argv[0]))
        exit(0)
    
    filename = sys.argv[1]
    
    # TODO: Better parsing code for options
    # Parse file to find expected convergence rate, polynomial order, e.t.c.
    expected_rate = -1.0
    order = -1
    problem_type = 'N/A'
    solution_name = 'N/A'
    regularize = True
    options_count = 0
    with open(filename, 'r') as f:
        for line in f:
            if line.find('--') != -1:
                options_count += 1
                
            if line.startswith('Expected'):
                index = line.find(':')
                assert index != -1
                expected_rate = float(line[index + 1:])
                continue
            
            o = line.find('--order')
            o = line.find('-o') if o == -1 else o
            if o != -1:
                o = line.find(' ', o)  # find next whitespace
                order = int(line[o + 1:])
                continue  # only 1 option per line
                
            p = line.find('--problem')
            p = line.find('-p') if p == -1 else p
            if p != -1:
                p = line.find(' ', p)
                problem_type = line[p + 1:][0]  # single character
                continue
            
            s = line.find('--solution')
            s = line.find('-s') if s == -1 else s
            if s != -1:
                s = line.find(' ', s)
                solution_name = line[s + 1:-1]  # ignore newline at end
                continue
                
            u = line.find('--unregularize')
            u = line.find('-ureg') if u == -1 else u
            if u != -1:
                regularize = False
                continue
    
    data = np.loadtxt(filename, skiprows=options_count + 3)
    conv_rate = np.mean(data[1:,1])  # estimated convergence rate
    h = data[:,-1]
    l2_err = data[:,0]
    
    plotname = os.path.basename(filename)
    plotname = plotname.split('.')[0] + '.png'
    plotname = os.path.join('plots', 'convergence', plotname)
    
    plt.figure()
    plt.title(r"Convergence of DG {} Dirac ({}) solution: '{}'".format(
        'regularized' if regularize else 'unregularized', problem_type, solution_name
    ))
    plt.xlabel(r"mesh diameter $h_{\mathrm{max}}$")
    plt.ylabel(r"$\mathsf{L}^2$ error")
    plt.xlim([0.05, 1.5])
    plt.ylim([0.3e-4, 1.5])
    plt.loglog(h, l2_err, '-o', label=r"order = %d, rate = %.2f" % (order, conv_rate))
    plt.loglog(h, h**expected_rate, '--', label=r"expected rate = %.2f" % (expected_rate,))
    plt.grid(True)
    plt.legend(loc='upper left')
    plt.savefig(plotname)
    plt.close()
    
