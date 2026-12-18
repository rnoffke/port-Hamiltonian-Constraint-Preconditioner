import numpy as np
import scipy as sp
import pyamg

from multipledispatch import dispatch


def full_gmres(A, b, x0=None, tol=1e-6, maxiter=100, M=None, callback=None, callback_type="rresidual"):
    """
    Solves the linear system Ax = b using the Full GMRES method (without restart).

    This implementation calculates the true (explicit) residual in every iteration 
    step. It is primarily intended for algorithmic debugging and analyzing convergence 
    behavior (e.g., residual drift), as the explicit calculation of the true residual 
    requires additional computation time.

    Parameters
    ----------
    A : {sparse matrix, ndarray, LinearOperator}
        The square system matrix of dimension N x N. It is internally converted to 
        a SciPy csc_array.
    b : ndarray
        The right-hand side of the linear system. A 1D array of length N.
    x0 : ndarray, optional
        The initial guess for the solution. If not provided, a vector of zeros 
        is used.
    tol : float, optional
        The tolerance for convergence based on the 2-norm of the true residual 
        (norm(b - Ax) < tol). Default is 1e-6.
    maxiter : int, optional
        The maximum number of iterations. Automatically capped at the system 
        size N if a larger value is passed. Default is 100.
    M : {LinearOperator, sparse matrix}, optional
        A left preconditioner for A. Must provide a `.matvec(v)` method that 
        computes M * v.
    callback : callable, optional
        A user-supplied function to call after each iteration. It is called as 
        `callback(res)`, where `res` is determined by `callback_type`.
    callback_type : {'rresidual', 'residual', 'prresidual'}, optional
        Determines which type of residual is passed to the callback:
        - 'rresidual' (default): Relative true residual (norm(b - Ax) / norm(b)).
        - 'residual': Absolute true residual (norm(b - Ax)).
        - 'prresidual': Preconditioned relative residual (norm(M(b - Ax)) / norm(b)).

    Returns
    -------
    xi : ndarray
        The converged solution vector (or the best approximation after maxiter iterations).
    """
    
    """ SETUP """
    # Make system matrix sparse
    A_sparse = sp.sparse.csc_array(A)
    # Read system size
    n = A_sparse.shape[0]
    maxiter = min(n, maxiter)
    # Set initial guess
    x = np.array(x0) if x0 is not None else np.zeros(n)
    # Determine initial residual
    r = b - A_sparse @ x
    bnrm2 = np.linalg.norm(b)
    # Set matrix to break when system Krylov subspace spanned
    krylov_breaks = False

    # Precondition residual if necessary
    if M is not None:
        r = M.matvec(r)

    # Initialize orthonormalization process
    # Create needed matrices
    H = np.zeros((maxiter + 2, maxiter +1))
    V = np.zeros((maxiter + 1, n))
    # Determine first basis vector
    beta = np.linalg.norm(r)
    v = r / beta
    V[0, :] = v
    

    """ ITERATIONS """
    for j in range(maxiter):
        """ ORTHONORMALIZATION """
        w = A_sparse @ V[j]
        # Check if w has to be preconditioned
        if M:
            w = M.matvec(w)
        # Consider every already known basis vector
        for i in range(j+1):
            H[i, j] = np.dot(w, V[i])
            w-= H[i, j] * V[i]
        # Determine new basis vector
        H[j+1, j] = np.linalg.norm(w)
        # Check if Krylov space spanned
        if H[j+1, j] < 1e-12:
            krylov_breaks = True
        # New basis vector
        V[j+1] = w / H[j+1, j]

        """ SOLVER """
        # Determine y
        # Setup minimization problem
        rhs = np.zeros(j+2)
        rhs[0] = beta
        # Solve for y
        y = np.linalg.lstsq(H[:j+2, :j+1], rhs)[0]
        # Determine x
        xi = x + y @ V[:j+1]
        r = b - A_sparse @ xi

        # Determine residual as given by parameter
        if callback_type == "prresidual":
            res_vector = M.matvec(r) / bnrm2
            res = np.linalg.norm(res_vector)
        elif callback_type == "residual":
            res = np.linalg.norm(r)
        else:
            res = np.linalg.norm(r) / bnrm2

        # Perform callback
        if callback:
            callback(res)

        # Break if Krylov breakdown
        if krylov_breaks:
            break

        # Check if needed tolerance is reached
        if res < tol:
            break

    # Return x
    return xi


def get_parametrized_ilu_solver(A, drop_tol=None, fill_factor=None):
    """
    Creates a preconfigured Incomplete LU (ILU) factorization solver for a given matrix.

    Automatically estimates reasonable values for drop tolerance and fill factor 
    based on the matrix size and non-zero entries if no explicit parameters are provided.

    Parameters
    ----------
    A : {sparse matrix, ndarray}
        The system matrix to be factorized. Will be converted to csc_matrix.
    drop_tol : float, optional
        Drop tolerance for the ILU factorization. Smaller values keep more elements. 
        If None, a value is estimated based on the system size (between 1e-6 and 1e-2).
    fill_factor : float, optional
        The fill factor for the ILU factorization. If None, it is estimated based 
        on the number of non-zeros, capped between 2 and 30.

    Returns
    -------
    ilut_solver : callable
        A function `ilut_solver(vector)` that solves the ILU-preconditioned system 
        for a given right-hand side vector.
    """
    # Check if we have to store in sparse format
    if not sp.sparse.isspmatrix_csc(A):
        SPPA_sparse = sp.sparse.csc_matrix(A)
    else:
        SPPA_sparse = A

    # Read needed parameters    
    N = SPPA_sparse.shape[0]
    nnz = SPPA_sparse.count_nonzero()
    
    # If configuration not given, determine smooth parameters
    if drop_tol is None or fill_factor is None:
        
        # Calculate the parameters such as a maximal number of non zero entries is not reached
        max_allowed_nnz = 200_000_000
        # Max allowed fill factor
        calculated_ffac = int(max_allowed_nnz / nnz)
        # Set boundaries for fill factor
        auto_ffac = max(2, min(30, calculated_ffac))

        # Drop tolerance based on the system size
        # Larger system -> smaller drop tolerance        
        calculated_dtol = 1e-4 * (N / 100_000)**0.8
        # Set boundaries for drop tolerance
        auto_dtol = max(1e-6, min(1e-2, calculated_dtol))

        # Set estimated values        
        dtol = drop_tol if drop_tol is not None else auto_dtol
        ffac = fill_factor if fill_factor is not None else auto_ffac
    else:
        dtol = drop_tol
        ffac = fill_factor

    
    # Try to perform solving step
    try:
        LU_solver = sp.sparse.linalg.spilu(
            SPPA_sparse, 
            drop_tol=dtol, 
            fill_factor=ffac
        )
    except RuntimeError as e:
        print("Raised Exception during SPILU!")
        raise e

    # Solving Function
    def ilut_solver(vector):
        return LU_solver.solve(vector)
    
    return ilut_solver


def get_simple_diagonal_preconditioner(A, B1, B2, D):
    """
    Constructs a block-diagonal preconditioner for saddle point problems.
    
    Approximates the (1,1) block 'A' with its diagonal elements (D_A) and 
    computes an approximate Schur complement: S ≈ C + B2 * D_A^-1 * B1.
    An ILU solver is used to invert the approximate Schur complement.
    
    Parameters
    ----------
    A : scipy.sparse matrix
        Top-left block matrix (n1 x n1).
    B1 : array-like or scipy.sparse matrix
        Top-right block matrix (n1 x n2).
    B2 : array-like or scipy.sparse matrix
        Bottom-left block matrix (n2 x n1).
    C : array-like or scipy.sparse matrix
        Bottom-right block matrix (n2 x n2).
        
    Returns
    -------
    callable
        A function `simple_preconditioner(vector)` that applies the 
        preconditioner to a given input vector.
    """
    B1_sparse = sp.sparse.csc_matrix(B1)
    B2_sparse = sp.sparse.csc_matrix(B2)
    D_sparse = sp.sparse.csc_matrix(D)
    
    # Invert the diagonal of A, safeguarded against division by zero
    A_diag = A.diagonal()
    DA_inv_array = 1. / np.where(np.abs(A_diag) > 1e-10, A_diag, 1)
    DA_inv = sp.sparse.diags(DA_inv_array) 

    n1 = A.shape[0]
    
    # Setup ILU solver for the approximate Schur complement
    S_solver = get_parametrized_ilu_solver(D_sparse - B2_sparse @ DA_inv @ B1_sparse)

    def simple_preconditioner(vector):
        x_upper = DA_inv @ vector[:n1]
        x_lower = S_solver(vector[n1:])
        
        return np.concat((x_upper, x_lower))
    
    return simple_preconditioner


def get_ilu_preconditioner(A, B1, B2, D):
    """
    Constructs an Incomplete LU (ILU) preconditioner for a 2x2 block matrix system.

    The function assembles the individual matrix blocks into a single sparse
    block matrix of the form:
        [ A   B1 ]
        [ B2   D ]
    and then generates an ILU solver for this complete system.

    Parameters
    ----------
    A : {sparse matrix, ndarray}
        The top-left block matrix.
    B1 : {sparse matrix, ndarray}
        The top-right block matrix.
    B2 : {sparse matrix, ndarray}
        The bottom-left block matrix.
    D : {sparse matrix, ndarray}
        The bottom-right block matrix.

    Returns
    -------
    ilut_solver : callable
        A function `ilut_solver(vector)` that solves the ILU-preconditioned
        system for a given right-hand side vector.
    """
    # Build complete system matrix    
    SPPA_sparse = sp.sparse.block_array([[A, B1], [B2, D]], format="csc")
    # Call backend solver with complete system matrix
    return get_parametrized_ilu_solver(SPPA_sparse)



def get_constraint_amg_preconditioner(A, B1, B2, D):
    """
    Builds a block-structured preconditioner for constrained (saddle-point) systems 
    using Algebraic Multigrid (AMG).

    The system is assumed to have a 2x2 block structure:
    [ A   B1 ]
    [ B2  C  ]
    The preconditioner approximates the Schur complement and uses PyAMG's 
    smoothed aggregation to solve the blocks.

    Parameters
    ----------
    A : sparse matrix
        The upper-left block of the system matrix.
    B1 : sparse matrix
        The upper-right block.
    B2 : sparse matrix
        The lower-left block.
    C : sparse matrix
        The lower-right block.

    Returns
    -------
    constraint_preconditioner : callable
        A preconditioning function `preconditioner(vector)` that applies the 
        block AMG inverse to a given combined vector (concatenation of f and g).
    """
    # Get sparse representation as well as diagonal approximation
    A_sparse = sp.sparse.csr_matrix(A)
    A_diag = A_sparse.diagonal()
    DA_inv = 1. / np.where(np.abs(A_diag) > 1e-10, A_diag, 1)
    B1_sparse = sp.sparse.csr_matrix(B1)
    B2_sparse = sp.sparse.csr_matrix(B2)
    D_sparse = sp.sparse.csr_matrix(D)

    # Determine dimensions
    n1 = A_sparse.shape[0]

    # Define AMG solver
    A_amg = pyamg.smoothed_aggregation_solver(A_sparse)
    A_solver = A_amg.aspreconditioner(cycle="V")

    # Build Schur solver
    S_approx = (D_sparse - B2_sparse.multiply(DA_inv) @ B1_sparse).tocsr()
    schur_amg = pyamg.smoothed_aggregation_solver(S_approx)
    schur_solver = schur_amg.aspreconditioner(cycle='V')

    # Build Preconditioner
    def constraint_preconditioner(vector):
        # Read rhs
        f = vector[:n1]
        g = vector[n1:]
        # Solve for lower part
        rhs_lower = g - B2_sparse @ A_solver.matvec(f)
        x_lower = schur_solver.matvec(rhs_lower)
        # Sove for upper part
        x_upper = A_solver.matvec((f - B1_sparse @ x_lower))
        # Return
        return np.concatenate((x_upper, x_lower))
    
    # Return function
    return constraint_preconditioner


def get_split_and_exlicit_solve_solver(A):
    """
    Splits the system matrix into a trivial (diagonal) and a non-trivial part 
    and returns a combined solver.

    Trivial degrees of freedom (DOFs) are identified as those having exactly one 
    entry in their respective row and column. These are solved explicitly via 
    diagonal inversion. The remaining non-trivial system is solved using an exact 
    LU factorization (for small systems) or an AMG preconditioner (for large systems).

    Parameters
    ----------
    A : sparse matrix
        The system matrix to be solved.

    Returns
    -------
    solver_func : callable
        A function `solver_func(b)` that takes a right-hand side vector `b`, 
        solves both subsystems, and returns the full reconstructed solution vector `x`.
    """
    # Make sparse CSR matrix if not the case
    if not sp.sparse.isspmatrix_csc(A):
        A = sp.sparse.csc_matrix(A)

    # Determine the DOFs that are not trivially defined
    # Count occurance of the entries in columns and rows
    nnz_per_row = A.getnnz(axis=1)
    nnz_per_col = A.getnnz(axis=0)
    
    # Extract diagonal
    diag_A = A.diagonal()

    # Obtain trivial part
    trivial_mask = (nnz_per_col == 1) & (nnz_per_row == 1) & (diag_A != 0)
    # Obtain non trivial system, i.e., remove the columns and rows determined to be trivial
    non_trivial_mask = ~trivial_mask
    
    # Extract the trivial matrices
    trivial_A = diag_A[trivial_mask]
    # Extract the non trivial system
    non_trivial_A = A[non_trivial_mask, :][:, non_trivial_mask]

    # Compute solvers
    # Compute trivial solver
    save_diag_inverse = 1. / np.where(abs(trivial_A) > 1e-14, trivial_A, 1)
    # Compute non trivial solver
    # For small systems solve explicitly
    N_non_trivial, _ = non_trivial_A.shape

    if N_non_trivial < 20_000:
        solver = sp.sparse.linalg.factorized(non_trivial_A)
    else:
        solver_ = pyamg.smoothed_aggregation_solver(non_trivial_A)
        solver_prec = solver_.aspreconditioner("V")

        def solver(v):
             x = solver_prec.matvec(v)
             return x
            
    def solver_func(b):
        # Extract trivial and non trivial right hand side
        trivial_b = b[trivial_mask]
        non_trivial_b = b[non_trivial_mask]

        # Solver steps
        # Solve trivial part
        trivial_x = save_diag_inverse * trivial_b
        # Solve non trivial part
        non_trivial_x = solver(non_trivial_b)
        
        # Extract full x
        # Create empty solution vector
        x = np.zeros_like(b)
        # Add trivial solution
        x[trivial_mask] = trivial_x
        # Add non trivial solution
        x[non_trivial_mask] = non_trivial_x

        # Return
        return x

    # Return solver
    return solver_func


@dispatch(object, object)
def get_widlund_solver(H, S, inner_solver=None):
    """
    Creates a Widlund solver for a system matrix already split into its 
    Hermitian and skew-Hermitian parts.

    Parameters
    ----------
    H : {sparse matrix, ndarray}
        The symmetric (Hermitian) part of the system matrix.
    S : {sparse matrix, ndarray}
        The skew-symmetric (skew-Hermitian) part of the system matrix.

    Returns
    -------
    solver : callable
        The configured backend solver function.
    """
    # Build matrices to call backend function
    H_sparse = sp.sparse.csc_array(H)
    S_sparse = sp.sparse.csc_array(S)
    # Get solver from backend
    if inner_solver is not None:
        solver = _get_widlund_inner_solver(H_sparse, S_sparse, symmetric_solver=inner_solver)
    else:
        solver = _get_widlund_inner_solver(H_sparse, S_sparse)
    # Return
    return solver


@dispatch(object, object, object, object)
@dispatch(object, object, object, object, bool)
def get_widlund_solver(A, B1, B2, D, inner_solver=None):
    """
    Creates a Widlund solver for a 2x2 block-structured saddle-point system.

    Parameters
    ----------
    A : {sparse matrix, ndarray}
        The upper-left block.
    B1 : {sparse matrix, ndarray}
        The upper-right block.
    B2 : {sparse matrix, ndarray}
        The lower-left block.
    C : {sparse matrix, ndarray}
        The lower-right block.

    Returns
    -------
    solver : callable
        The configured backend solver function.
    """
    # Check wether a row has to be negated
    A_sparse = sp.sparse.block_array([[A, B1], [B2, D]], format="csc")
    # Determine splitting
    H_sparse = 0.5 * (A_sparse + A_sparse.T)
    S_sparse = 0.5 * (A_sparse - A_sparse.T)

    # Call backend matrix to get solver
    if inner_solver is not None:
        solver = _get_widlund_inner_solver(H_sparse, S_sparse, symmetric_solver=inner_solver)
    else:
        solver = _get_widlund_inner_solver(H_sparse, S_sparse)
    # Return
    return solver


def _get_widlund_inner_solver(H, S, symmetric_solver="factorization"):
    """
    Backend solver implementing the Widlund iteration (short recurrence CGW) 
    for the Schur complement.

    Parameters
    ----------
    H : sparse matrix
        The symmetric (Hermitian) part of the system matrix.
    S : sparse matrix
        The skew-symmetric (skew-Hermitian) part of the system matrix.
    symmetric_solver : str, optional
        Identifier for the strategy used to solve the symmetric subsystem 
        (e.g., "split_solve" or "factorization"). Default is "factorization".

    Returns
    -------
    solver : callable
        A function `solver(rhs, x0, tol=1e-6, maxiter=40, callback=None, callback_type="rresidual")` 
        that performs the iterative solver steps and returns the Krylov approximation.
    """
    # Translate matries
    H_sparse = H
    S_sparse = S
    A_sparse = H_sparse + S_sparse
    # Read size
    N, _ = A_sparse.shape

    # Determine solver for symmetric part
    if symmetric_solver == "exact" or N < 20_000:
        H_solver = sp.sparse.linalg.factorized(H_sparse.tocsc())
    elif symmetric_solver == "split_solve" or N > 100_000:
        H_solver = get_split_and_exlicit_solve_solver(H_sparse)
    else:
        H_solver = get_parametrized_ilu_solver(H_sparse)
        
        
    # Build Solver
    def solver(rhs, tol=1e-6, maxiter=40, callback=None, callback_type="rresidual"):
        # Copy right hand side
        rhs_pd = rhs
            
        # Init parameters
        # Approximation of the solution vector
        u_current = np.zeros_like(rhs)
        u_last = np.zeros_like(rhs)
        
        # Basis vecctor parameters
        alpha = 1
        beta = 0
        rho_current = 0
        rho_last = 0
        
        # Residual
        residual = rhs_pd
        
        # Store initial residual
        init_res = np.linalg.norm(residual)
        init_res_l2 = init_res if init_res > 1e-14 else 1.0

        iterations = 0
        
        # Loop
        for l in range(maxiter):
            iterations += 1
            # Determine new basis vector
            basis_vector = H_solver(residual)
            
            # Determine new basis parameters
            rho_last = rho_current
            rho_current = basis_vector.T @ H_sparse @ basis_vector
            
            # Make difference if in first iteration, since alpha is 1 then
            if l > 0:
                beta = -alpha * rho_current / rho_last if abs(rho_last) > 1e-14 else -alpha * rho_current
                alpha = 1 - beta 
                
            # Determine omega
            omega = 1 / alpha
            
            # Compute update of approximation and residual
            u_update = u_last + omega * (basis_vector + u_current - u_last)
            residual = rhs_pd - A_sparse @ u_update

            # Determine residual like specified 
            if callback_type == "rresidual":
                residual_l2 = np.linalg.norm(residual) / init_res_l2
            else:
                residual_l2 = np.linalg.norm(residual)

            # Perform callback if needed 
            if callback:
                callback(residual_l2)
           
            # Update variables
            u_last = u_current
            u_current = u_update

            # Check stopping criterion
            if residual_l2 < tol:
                break
        return u_current, iterations
    
    # Return Solver Function
    return solver


def get_flexible_galerkin_solver(H, S):
    """
    Creates a flexible Galerkin (Krylov) solver for a system split into its
    symmetric and skew-symmetric parts.

    The solver is based on the flexible Krylov subspace method by
    M. Diab, A. Frommer and K. Kahl (2022), adapted for real-valued matrices.
    The symmetric part is inverted approximately using an exact factorization
    (small systems), a split-and-solve approach (large systems), or an ILU
    preconditioner (medium systems).

    Parameters
    ----------
    H : {sparse matrix, ndarray}
        The symmetric (Hermitian) part of the system matrix.
    S : {sparse matrix, ndarray}
        The skew-symmetric (skew-Hermitian) part of the system matrix.

    Returns
    -------
    solver : callable
        A function `solver(b, tol=1e-6, x0=None, maxiter=100)` that performs
        the iterative solve and returns a tuple `(x, iterations)`.
    """
    A_sparse = sp.sparse.csr_matrix(H + S)
    H_sparse = sp.sparse.csr_matrix(H)
    # Determine splitting from given system matrix
    N = A_sparse.shape[0]
    #  Determine non exact solver for symmetric part

    # Determine solver for symmetric part
    if N < 20_000:
        inexact_solver = sp.sparse.linalg.factorized(H_sparse.tocsc())
    elif N > 100_000:
        inexact_solver = get_split_and_exlicit_solve_solver(H_sparse)
    else:
        inexact_solver = get_parametrized_ilu_solver(H_sparse)
    
        
    # Define inner solver
    def solver(b, tol=1e-6, x0=None, maxiter=100):
        """
        Performs the flexible Galerkin iteration for the system (H + S) x = b.

        Parameters
        ----------
        b : ndarray
            The right-hand side vector of the linear system.
        tol : float, optional
            Convergence tolerance for the relative residual. Default is 1e-6.
        x0 : ndarray, optional
            Initial guess for the solution. If None, a zero vector is used.
        maxiter : int, optional
            Maximum number of iterations. Default is 100.

        Returns
        -------
        x : ndarray
            The approximate solution vector.
        iterations : int
            The number of iterations performed.
        """

        # Read system size
        N, _ = A_sparse.shape
        # Initial norm
        init_norm = np.linalg.norm(b)

        if init_norm == 0:
            return np.zeros_like(b), 0

        # Setup initial guesses and residuals
        ## Initial guess if given
        x = x0 if x0 is not None else np.zeros_like(b)
        ## Initial residual
        r = b - A_sparse.dot(x)

        # Setup lanczos vectors
        v_old = np.zeros(N)
        z_old = np.zeros(N)
        # Apply H inverse approximation
        z = inexact_solver(r)

        # Determine Lanczos scaling parameters
        beta0 = np.sqrt(np.abs(np.dot(z, r)))
        relres = 1
        # Determine new vectors
        v = (1/beta0) * r 
        z = (1/beta0) * z

        y_old = np.zeros(N)
        y_veryold = np.zeros(N)

        # Stpre last two Givens rotations
        # Before last
        s_veryold = 0
        c_veryold = 1
        # Last
        s_old = 0
        c_old = 1

        epsilont = beta0
        epsilon = 0
        epsilont_old = 0


        alphat_old = 0
        alphatt_old = 1

        residuals = []
        iterations = 0
        # Iterate
        for i in range(maxiter):
            iterations += 1
            # Determine new basis vector
            w = A_sparse.dot(z)
            alpha = np.dot(z, w)
            w -= alpha * v
            delta = np.dot(z_old, w)
            w -= delta * v_old

            # Perform preconditioning step
            wp = inexact_solver(w)
            # Determine beta based on preconditioned w
            beta = np.sqrt(np.abs(np.dot(wp, w)))

            # Shift storage values
            v_old = v
            v = w / beta

            # Perform givens rotations
            ## Second to last Givens rotation
            gammat = s_veryold * delta
            deltatt = c_veryold * delta
            ## Last Givens rotation
            deltat = c_old * deltatt + s_old * alpha
            alphatt = -s_old * deltatt + c_old * alpha
            ## Apply Givens rotation
            alphat = np.sqrt(alphatt**2 + beta**2)
            c = alphatt / alphat
            s = beta / alphat

            # Update y and x
            ## y
            y = (1 / alphatt) * (z - deltat * y_old - gammat * y_veryold)
            ## x
            x += epsilont * y + (epsilon - epsilont_old * (alphat_old / alphatt_old)) * y_old

            # Update epsilon entries
            epsilont_old = epsilont
            epsilon = c * epsilont
            epsilont = -s * epsilont

            # Update for next iteration
            z_old = z
            z = wp / beta

            y_veryold = y_old
            y_old = (alphatt / alphat) * y

            # Shift 
            s_veryold = s_old
            c_veryold = c_old
            s_old = s
            c_old = c

            alphat_old = alphat
            alphatt_old = alphatt

            # Determine residual
            ## Residual
            r = b - A_sparse.dot(x)

            relres = np.linalg.norm(r) / init_norm
            residuals.append(relres)

            if relres < tol:
                break


        # Return
        return x, iterations

    # Return solver
    return solver


def cgw_scaled_solve(S_hat, alpha, b, tol=1e-2, max_iter=200):
    """
    Solves the scaled shifted skew-symmetric system (I + S_hat) x = (1/alpha) * b
    using the CGW (Concus-Golub-Widlund) iteration.

    Parameters
    ----------
    S_hat : sparse matrix
        The pre-scaled skew-symmetric part of the system matrix (including the 1/alpha factor).
    alpha : float
        The shift parameter used to scale the right-hand side.
    b : ndarray
        The right-hand side vector of the unscaled system.
    tol : float, optional
        Convergence tolerance for the relative residual. Default is 1e-2.
    max_iter : int, optional
        Maximum number of iterations. Default is 200.

    Returns
    -------
    x : ndarray
        The approximate solution vector of the scaled system.
    iterations : int
        The number of iterations performed.
    """
    b_s = (1.0 / alpha) * b
    norm_b_sq = float(np.dot(b_s, b_s))
    if norm_b_sq == 0.0:
        return np.zeros_like(b_s), 0

    tol_sq_target = (tol * tol) * norm_b_sq

    x_prev = np.zeros_like(b_s)
    x = b_s.copy()
    rho_prev = norm_b_sq
    omega_prev = 1.0

    for i in range(1, max_iter + 1):
        r = S_hat @ x
        r += x
        np.subtract(b_s, r, out=r)

        rho = float(np.dot(r, r))
        if tol > 0.0 and rho <= tol_sq_target:
            return x, i

        omega = 1.0 / (1.0 + (rho / rho_prev) / omega_prev)

        x_prev *= (1.0 - omega)
        r += x
        r *= omega
        x_prev += r

        x_prev, x = x, x_prev
        rho_prev, omega_prev = rho, omega

    return x, max_iter


def _estimate_lhss_beta(H_tilde, S_tilde):
    """
    Estimates the optimal stabilization parameter beta for the LHSS iteration
    using the estimator by Li, Huang and Liu (2007), adapted by Yang.

    The estimator computes beta = ||H_tilde * S_tilde||_F^2 / <H_tilde * S_tilde, S_tilde>.
    If the denominator is non-positive or the numerator is negligible, beta defaults to 1.0.

    Parameters
    ----------
    H_tilde : sparse matrix
        The scaled symmetric (Hermitian) part of the system matrix.
    S_tilde : sparse matrix
        The scaled skew-symmetric part of the system matrix.

    Returns
    -------
    beta : float
        The estimated optimal stabilization parameter.
    """
    HS = (H_tilde @ S_tilde).tocsr()
    HS.eliminate_zeros()

    num = np.dot(HS.data, HS.data)
    den = HS.multiply(S_tilde).sum()
    if abs(num) < 1e-16 or den <= 0.0:
        return 1.0
    return num / den



def get_plhss_solver(A, S_tol=5e-1, S_maxiter=200):
    """
    Creates a preconditioned lopsided HSS (PGHSS) solver for a nonsymmetric system matrix.

    The matrix is split into its symmetric (H) and skew-symmetric (S) parts.
    A diagonal scaling based on H is applied, and the optimal stabilization
    parameter beta is estimated via `_estimate_lhss_beta`. The symmetric part
    is solved with a split-and-explicit solver, and the skew-symmetric part
    with a scaled CGW iteration.

    Parameters
    ----------
    A : sparse matrix
        The nonsymmetric system matrix to be solved.
    S_tol : float, optional
        Tolerance for the inner CGW solve of the skew-symmetric part. Default is 5e-1.
    S_maxiter : int, optional
        Maximum iterations for the inner CGW solve. Default is 200.

    Returns
    -------
    solver : callable
        A function `solver(b, x0=None, tol=1e-4, maxiter=10)` that performs the
        PGHSS iteration and returns a tuple `(x, iterations)`.
    """
    # Determine symmetric and skew symmetric part
    ## Symmetric part
    H = 0.5 * (A + A.T)
    H.eliminate_zeros()
    ## Skew-symmetric part
    S = 0.5 * (A - A.T)
    S.eliminate_zeros()

    # Determine system size
    N, _ = H.shape

    # Determine stabilization matrix
    P_diag = H.diagonal()

    # Build scaled systems
    ## Build inverse square-root stabilizer
    p_inv_sqrt = np.sqrt(1. / np.where(P_diag > 1e-16, P_diag, 1)) # np.sqrt(1. / P_diag)
    P_inv_sqrt = sp.sparse.diags(p_inv_sqrt)
    ## Build (skew-) sym. part
    H_tilde = P_inv_sqrt @ H @ P_inv_sqrt
    S_tilde = P_inv_sqrt @ S @ P_inv_sqrt
    
    # Determine optimal beta approximation on scaled matrices
    ## Use estimator by Li, Huang and Liu (2007)
    ## Choose alpha as 0 since H is already spd
    alpha = 0
    ## Use adapted estimator by Yang
    beta = _estimate_lhss_beta(H_tilde, S_tilde)

    # Setup solvers for symmetric and skew-symmetric part
    ## Symmetric part
    H_tilde_solver = get_split_and_exlicit_solve_solver(alpha * sp.sparse.eye(N) + H_tilde)
    H_solver = lambda v: p_inv_sqrt * H_tilde_solver(p_inv_sqrt*v)
    ## Skew-symmetric part
    S_hat = ((1.0 / beta) * S_tilde).tocsr()

    def S_solver(v):
        sxk, it = cgw_scaled_solve(S_hat, b=p_inv_sqrt*v, alpha=beta, max_iter=S_maxiter, tol=S_tol)
        return p_inv_sqrt * sxk

    # Define solver function
    def solver(b, x0=None, tol=1e-4, maxiter=10):
        # Setup
        ## Initial residual and right-hand side norm
        rel_res = 1

        ## Initial guess and residual
        if x0 is None:
            xk = np.zeros_like(b)
            rk = b.copy()
        else:
            xk = np.array(x0)
            rk = b - A@xk

        ## Initial relative residual
        b_norm = np.linalg.norm(b)
                
        # Iterate
        iterations = 0
        for _ in range(maxiter):
            # Update number of iterations
            iterations += 1

            # Solve sym./skew-sym. part
            ## Solve for symmetric part
            dk = H_solver(rk)
            ## Solve for skew-symmetric part
            dk = S_solver(P_diag * dk)

            # Update solution
            xk += (alpha + beta) * dk
            # Update residual
            rk = b - A @ xk

            # Check stopping criterion
            ## Compute relative residual
            rel_res = np.linalg.norm(rk) / b_norm
            ## Check criterion
            if rel_res < tol:
                break

        # Return solution
        return xk, iterations

    # Return solver
    return solver


def get_ph_constraint_preconditioner(A, B1, B2, D, schur_complement_solver="widlund"):
    """
    Creates a Port-Hamiltonian (PH) inspired constraint preconditioner.

    Utilizes PyAMG for the main block `A` (if large enough) and an iterative 
    Widlund solver for the Schur complement. The C block is split into its 
    Hermitian and skew-Hermitian parts to form the inner system.

    Parameters
    ----------
    A : sparse matrix
        The upper-left block of the saddle-point system.
    B1 : sparse matrix
        The upper-right block.
    B2 : sparse matrix
        The lower-left block.
    C : sparse matrix
        The lower-right block. Mind that this implementation negates C internally.

    Returns
    -------
    preconditioner : callable
        A function `preconditioner(v)` that solves the saddle-point system 
        for a given input vector `v`.
    """
    ##############################################################################
    # Setup
    ##############################################################################
    # Determine SPP Representations
    A_sparse = sp.sparse.csc_array(A)
    B1_sparse = sp.sparse.csr_array(B1)
    B2_sparse = sp.sparse.csr_array(B2)
    D_sparse = sp.sparse.csr_array(D)

    # Determine Shapes
    N1 = A_sparse.shape[0]
    ##############################################################################
    # Precompute what we need multiple times
    ##############################################################################
    # Solver for A
    if N1 < 1000:
        G_solver = sp.sparse.linalg.factorized(A_sparse)
    else:
        G_solver = get_split_and_exlicit_solve_solver(A_sparse)

    # Define solver for Schur complement
    if "widlund" in schur_complement_solver:
        # Define maximal iterations in Widlund method
        schur_solver_inner_maxiter = 30
        # Splitting in Hermetian and Skew Hermetian Part
        H1 = 0.5*(D_sparse + D_sparse.T)
        H1.eliminate_zeros()
        S1 = 0.5*(D_sparse - D_sparse.T)
        S1.eliminate_zeros()
        # Define tolerance for Schur solver
        schur_tol = 5e-1
        # Define solver
        schur_solver = _get_widlund_inner_solver(H1, S1)
    elif "plhss" in schur_complement_solver:
        # Define maximal HSS iterations
        schur_solver_inner_maxiter = 2
        # Define tolerance for Schur solver
        schur_tol = 5e-1
        # Create solver
        schur_solver = get_plhss_solver(D_sparse, S_tol=3e-1, S_maxiter=30)
    elif "flex_gal" in schur_complement_solver:
        # Splitting in Hermetian and Skew Hermetian Part
        H1 = 0.5*(D_sparse + D_sparse.T)        
        H1.eliminate_zeros()
        S1 = 0.5*(D_sparse - D_sparse.T)
        S1.eliminate_zeros()
        # Define maximal iterations in Widlund method
        schur_solver_inner_maxiter = 30
        # Define tolerance for Schur solver
        schur_tol = 5e-1
        # Define solver
        schur_solver = get_flexible_galerkin_solver(H1, S1)
    else:
        raise Exception(f"The solver {schur_complement_solver} is not defined. Choose from 'widlund', 'plhss' and flex_gal'.")

    ##############################################################################
    # SOLVER
    ##############################################################################
    def S1_solver(v):
        # Perform schur solver step
        v_flat = v.ravel()
        xschur, iter = schur_solver(v_flat, maxiter=schur_solver_inner_maxiter, tol=schur_tol)
        # Return Result
        return xschur

    ##############################################################################
    # FINAL PRECONDITIONER
    ##############################################################################
    def preconditioner(v):
        # Read upper and lower part of input matrix (f, g)
        f = v[:N1]
        g = v[N1:]
        # Determine right hand side of Schur Complement
        rhs_schur = g - B2_sparse @ G_solver(f)
        # Solve Schur Complement
        y = S1_solver(rhs_schur)
        # Substitute into solution for x
        x = G_solver(f - B1_sparse @ y)
        # Return
        return np.concatenate((x, y))
    
    # Return Preconditioning Function
    return preconditioner
