from sympy import *
init_printing()

if __name__ == '__main__':
    # Components of unit normal vector
    n1, n2, n3 = symbols('n1, n2, n3', real=True)
    
    # Define boundary field \mathcal{N}
    N = Matrix([
        [0,  n1,  n2,  n3, 0,  0,  0,  0],
        [n1, 0,   0,   0,  0, -n3, n2, 0],
        [n2, 0,   0,   0,  n3, 0, -n1, 0],
        [n3, 0,   0,   0, -n2, n1, 0,  0],
        [0,  0,   n3, -n2, 0,  0,  0,  n1],
        [0, -n3,  0,   n1, 0,  0,  0,  n2],
        [0,  n2, -n1,  0,  0,  0,  0,  n3],
        [0,  0,   0,   0,  n1, n2, n3, 0]
    ])
        
    # Diagonalize matrix
    assert N.is_symmetric()
    V, D = N.diagonalize()
    # Note: '==' (exact) structural equality
    assert simplify(V * D * V.inv()) == N  # sanity check
    
    # Report eigenvalues
    normal_square_expr = n1**2 + n2**2 + n3**2
    print("Eigenvalues of N:")
    pprint(D.subs(normal_square_expr, 1).diagonal())
    # Compute |\Lambda|
    D = abs(D)
    
    # Compute \mathcal{S}_F while substituting unit vector constraint on n1, n2, n3
    S_F = simplify(V * D * V.inv()).subs(normal_square_expr, 1)
    print("Interface operator S_F = V * |D| * V^-1:")
    pprint(S_F)
    print(f"S_F == I_8?: {S_F == eye(8)}")
