import matplotlib.pyplot as plt
import numpy as np
import scipy as sp
import time


class PreconditioningBenchmarkResult:
    """
    Stores benchmark data collected during a linear solver run with a specific preconditioner.

    Parameters
    ----------
    preconditioner_name : str
        Name identifier of the preconditioner used.
    wall_clock_time : float
        Total wall-clock time of the solve in seconds.
    iterations_needed : int
        Number of iterations performed.
    final_result_vector : ndarray
        The solution vector at the end of the solve.
    residual_evolution : list of float
        Residual norm at each iteration.
    time_evolution : list of float
        Elapsed time at each iteration.
    setup_time : float, optional
        Time spent in preconditioner setup. Default is 0.0.
    """
    def __init__(self, preconditioner_name, wall_clock_time, iterations_needed, final_result_vector, residual_evolution, time_evolution, setup_time=0.0):
        """
        Initialize the benchmark result object with the metrics tracked during the solving process.
        """
        self.preconditioner_name = preconditioner_name
        self.wall_clock_time = wall_clock_time
        self.iterations_needed = iterations_needed
        self.final_result_vector = final_result_vector
        self.residual_evolution = residual_evolution
        self.time_evolution = time_evolution
        self.setup_time = setup_time


class Debugger:
    """
    A callable tracking tool used as a callback in iterative solvers to record residuals and elapsed time.
    """
    def __init__(self):
        """
        Initialize the debugger with empty residual/time lists and start the wall-clock timer.
        """
        # Set up lists to track our solver's progress over time
        self.debug_residuals = []
        self.debug_no = 0
        # Store time for setup
        self.setup_time = 0
        
        # Start the clock to measure the total wall-clock time
        self.debug_start_time = time.time()
        
        # Keep track of the elapsed time at each iteration
        self.times = []

    def set_preconditioner_initialized(self):
        """
        Record the elapsed time since debugger initialization as the preconditioner setup time.
        """
        self.setup_time = time.time() - self.debug_start_time
        
    def __call__(self, *args, **kwds):
        """
        Called at each iteration of the solver. Records the current residual and elapsed time.
        """
        # Save the current residual (usually passed as the first argument by the solver)
        self.debug_residuals.append(args[0])
        # Record how much time has passed since we initialized the debugger
        self.times.append(time.time() - self.debug_start_time)
        self.debug_no += 1

    def finish_debug(self, preconditioner_name, final_result_vector):
        """
        Finalize the tracking and return a structured benchmark result object.

        Parameters
        ----------
        preconditioner_name : str
            Name identifier of the preconditioner used.
        final_result_vector : ndarray
            The solution vector at the end of the solve.

        Returns
        -------
        PreconditioningBenchmarkResult
            The populated benchmark result object.
        """
        # Calculate the final wall-clock time taken
        needed_time = time.time() - self.debug_start_time
        
        # Pack our tracked data into a structured result object
        debug_obj = PreconditioningBenchmarkResult(
            preconditioner_name=preconditioner_name,
            wall_clock_time=needed_time,
            iterations_needed=len(self.debug_residuals),
            final_result_vector=final_result_vector,
            residual_evolution=self.debug_residuals,
            time_evolution=self.times,
            setup_time=self.setup_time
        )
        return debug_obj


class FlexibleDebugger(Debugger):
    """
    An extended debugger that tracks relative residuals by calculating the true residual
    against the right-hand side and scaling it by the initial residual.

    Parameters
    ----------
    A : {sparse matrix, ndarray}
        The system matrix used to compute true residuals.
    rhs : ndarray
        The right-hand side vector of the linear system.
    x0 : ndarray
        The initial guess (kept for API compatibility; the initial residual
        is computed as norm(rhs)).
    """
    def __init__(self, A, rhs, x0):     
        # Keep references to the system matrix and the right-hand side vector
        self.A = A
        self.rhs = rhs
        
        # Initialize the base tracking variables and the timer
        super().__init__()
        
        # Calculate the initial absolute residual norm to scale future residuals
        self.initial_residual = np.linalg.norm(rhs)# np.linalg.norm(rhs - A @ x0)

    def __call__(self, *args, **kwargs):
        """
        Called at each iteration. Computes the true absolute residual norm and records it
        together with the elapsed time.

        Parameters
        ----------
        *args
            The first positional argument is the current solution guess.
        **kwargs
            Ignored keyword arguments.
        """
        # Compute the absolute residual norm for the current solution guess
        current_residual = np.linalg.norm(self.rhs - self.A @ args[0])
        self.debug_residuals.append(current_residual)
        
        # Log the timestamp for this iteration
        self.times.append(time.time() - self.debug_start_time)
        self.debug_no += 1

    def finish_debug(self, preconditioner_name, final_result_vector):
        """
        Normalize the tracked absolute residuals to relative residuals and finalize
        the benchmark result.

        Parameters
        ----------
        preconditioner_name : str
            Name identifier of the preconditioner used.
        final_result_vector : ndarray
            The solution vector at the end of the solve.

        Returns
        -------
        PreconditioningBenchmarkResult
            The populated benchmark result object with relative residuals.
        """
        # Normalize all tracked residuals against the starting residual
        self.debug_residuals = list(np.array(self.debug_residuals) / self.initial_residual)
        return super().finish_debug(preconditioner_name, final_result_vector)


class IterationAnalysis:
    """
    Provides tools to analyze, scale, print, and plot a collection of PreconditioningBenchmarkResult objects.

    Parameters
    ----------
    result_list : list of PreconditioningBenchmarkResult
        The benchmark results to analyze.
    model_name : str
        Display name of the model or problem being analyzed.
    system_matrix : sparse matrix, optional
        The system matrix, used to compute and display matrix statistics
        (NNZ ratio, H/S norm decomposition).
    """
    def __init__(self, result_list: list, model_name: str, system_matrix=None):
        self.raw_results = result_list
        self.model_name = model_name
        self.systen_matrix = system_matrix

    def _scale_to_accuracy(self, accuracy):
        """
        Truncate each result's evolution arrays at the first iteration where the
        residual falls below the given accuracy threshold.

        Parameters
        ----------
        accuracy : float
            The residual accuracy threshold used for truncation.

        Returns
        -------
        list of PreconditioningBenchmarkResult
            The truncated benchmark results.
        """
        scaled_results = []
        for result in self.raw_results:
            name = result.preconditioner_name
            residuals = np.array(result.residual_evolution)
            if np.any(residuals < accuracy):
                index = int(np.where(residuals < accuracy)[0][0])
            else:
                index = len(residuals) - 1

            scaled_result_vector = result.final_result_vector
            scaled_iterations = index + 1
            scaled_residual_evolution = result.residual_evolution[:index + 1]
            scaled_time_evolution = result.time_evolution[:index + 1]
            scaled_wall_clock_time = result.time_evolution[index]
            scaled_setup_time = result.setup_time

            res_obj = PreconditioningBenchmarkResult(
                name, scaled_wall_clock_time, scaled_iterations, scaled_result_vector, 
                scaled_residual_evolution, scaled_time_evolution, scaled_setup_time
            )
            scaled_results.append(res_obj)
        return scaled_results
    
    def print_analyzation(self, scale_accuracy=None, considered_names=None):
        """
        Print a formatted summary table of the benchmark results.

        Parameters
        ----------
        scale_accuracy : float, optional
            If given, results are truncated at this residual accuracy before printing.
        considered_names : list of str, optional
            If given, only results whose preconditioner name is in this list are printed.
        """
        if scale_accuracy is not None:
            scaled = self._scale_to_accuracy(scale_accuracy)
        else:
            scaled = self.raw_results

        if considered_names is not None:
            considered = [s for s in scaled if s.preconditioner_name in considered_names]
        else:
            considered = scaled

        title = self.model_name
        if scale_accuracy is not None:
            title += f" Acc. {scale_accuracy:2.1e}"
        if self.systen_matrix is not None:
            N, _ = self.systen_matrix.shape
            system_size = N*N
            nnz = self.systen_matrix.nnz
            title += f" NNZ: {nnz / system_size * 100:8.7f}%"

            # Determine Frobenius norm of scaled A, H, S and give ratio
            ## Determine splitting 
            H = 0.5 * (self.systen_matrix + self.systen_matrix.T)
            S = 0.5 * (self.systen_matrix - self.systen_matrix.T)
            ## Perform scaling
            P_diag_inv = 1 / np.where(abs(H.diagonal()) > 1e-16, H.diagonal(), 1)
            P_sqrt_inv = sp.sparse.diags_array(np.sqrt(abs(P_diag_inv)))
            A_tilde = P_sqrt_inv @ self.systen_matrix @ P_sqrt_inv
            H_tilde = P_sqrt_inv @ H @ P_sqrt_inv
            S_tilde = P_sqrt_inv @ S @ P_sqrt_inv
            ## Determine norms
            A_norm = sp.sparse.linalg.norm(A_tilde, ord="fro")
            H_norm = sp.sparse.linalg.norm(H_tilde, ord="fro")
            S_norm = sp.sparse.linalg.norm(S_tilde, ord="fro")
            ## Update title
            title += "\n"
            title += f"H: {(H_norm / A_norm)**2 * 100:8.6f}% S: {(S_norm / A_norm)**2 * 100:8.6f}% Check A: {((H_norm / A_norm)**2 + (S_norm / A_norm)**2) * 100:6.4f}%"

        print("---------------------------------------------------------------------------")
        print(title)
        print("-----------------------------------------------------------------------------------")
        print("| SOLVER                               |  rel. res.       |  Setup Time     | ComputeTime   |  Needed Iterations     |")
        print("|--------------------------------------|------------------|-----------------|---------------|------------------------|")

        for res in considered:
            name = res.preconditioner_name
            rel_res = res.residual_evolution[-1]
            needed_t = res.time_evolution[-1]
            needed_setup_t = res.setup_time
            needed_it = len(res.residual_evolution)
            print(f"| {name:36s} |   {rel_res:6.4e}     |{needed_setup_t:7.4f} /{needed_t-needed_setup_t:7.4f} | {needed_t:7.4f} [s]   |  {needed_it:21d} |")
    

    def plot_analyzation(self, scale_accuracy=None, considered_names=None, maxiter=300, highlight_last=False, file=None):
        """
        Plot a two-panel performance comparison: wall-clock time / iteration count
        and relative residual evolution.

        Parameters
        ----------
        scale_accuracy : float, optional
            If given, results are truncated at this residual accuracy and the
            residual plot y-axis is bounded below by this value.
        considered_names : list of str, optional
            If given, only results whose preconditioner name is in this list are plotted.
        maxiter : int, optional
            Maximum number of iterations shown in the residual evolution plot. Default is 300.
        highlight_last : int, optional
            If positive, the last `highlight_last` results are visually highlighted. Default is False.
        file : str, optional
            If given, the figure is saved to this path.
        """
        if scale_accuracy is not None:
            scaled = self._scale_to_accuracy(scale_accuracy)
        else:
            scaled = self.raw_results

        if considered_names is not None:
            considered = []
            for name in considered_names:
                for s in scaled:
                    if s.preconditioner_name == name:
                        considered.append(s)
        else:
            considered = scaled

        names = [c.preconditioner_name for c in considered]
        print_names = names
        times = [c.wall_clock_time for c in considered]
        iterations = [c.iterations_needed for c in considered]
        residual_evolutions = [c.residual_evolution for c in considered]
        setup_times = [c.setup_time for c in considered]
        
        has_converged = [
            (c.residual_evolution[-1] <= scale_accuracy) if scale_accuracy else True 
            for c in considered
        ]

        fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    
        x = np.arange(len(names))
        width = 0.35  
        
        ax2 = ax[0].twinx()
        
        color_time = '#457B9D'    
        color_setup = '#1D3557'   
        color_iters = '#E76F51'   

        colors_time_list = [color_time] * len(names)
        colors_setup_list = [color_setup] * len(names) 
        colors_iters_list = [color_iters] * len(names)

        if highlight_last and len(names) > 0:
            for k in range(1, highlight_last+1):
                colors_time_list[-k] = "#06115A"  
                colors_setup_list[-k] = "#02082E"
                colors_iters_list[-k] = "#D62828" 
        
        bars1 = ax[0].bar(x - width/2, times, width, color=colors_time_list, label='Total Time [s]', zorder=3)
        bars2 = ax2.bar(x + width/2, iterations, width, color=colors_iters_list, label='Iterations', zorder=3)
        
        ax[0].spines['top'].set_visible(False)
        ax2.spines['top'].set_visible(False)
        ax[0].grid(axis='y', linestyle='--', alpha=0.4, color='#9CA3AF', zorder=0)
        
        for i, (b1, b2, it, converged) in enumerate(zip(bars1, bars2, iterations, has_converged)):
            ax[0].annotate(f'{times[i]:.1f}s',
                           xy=(b1.get_x() + b1.get_width() / 2, b1.get_height()),
                           xytext=(0, 3), textcoords="offset points",
                           ha='center', va='bottom', fontsize=9, rotation=90)
            
            if not converged:
                label_text = 'DNC'
                label_color = '#E63946' 
                font_weight = 'bold'
            else:
                label_text = str(it)
                label_color = '#1F2937'
                font_weight = 'normal'
                
            ax2.annotate(label_text,
                         xy=(b2.get_x() + b2.get_width() / 2, b2.get_height()),
                         xytext=(0, 3), textcoords="offset points",
                         ha='center', va='bottom', fontsize=9, 
                         color=label_color, fontweight=font_weight, rotation=90)

        ax[0].set_xticks(x)
        tick_labels = ax[0].set_xticklabels(print_names, rotation=45, ha='right')
        
        if highlight_last and len(tick_labels) > 0:
            for k in range(1, highlight_last+1):
                tick_labels[-k].set_fontweight('bold')

        ax[0].set_ylabel('Wall Clock Time [s]', color=color_time, fontweight='bold')
        ax2.set_ylabel('Iterations', color=color_iters, fontweight='bold')
        ax[0].set_title('Performance Comparison', pad=15)

        ax[1].spines['top'].set_visible(False)
        ax[1].spines['right'].set_visible(False)
        ax[1].grid(axis='y', linestyle='--', alpha=0.4, color='#9CA3AF', zorder=0)
        
        elegant_colors = [
            '#1B3A4B', 
            '#9B2226', 
            '#006D77', 
            '#CA6702', 
            '#523A28', 
            '#457B9D', 
            '#6D597A', 
            '#283618'  
        ]
        
        for i, (res, name, pname) in enumerate(zip(residual_evolutions, names, print_names)):
            res_plot = list(res)
            if maxiter and len(res_plot) > maxiter:
                res_plot = res_plot[:maxiter]
            
            res_plot = [1.0] + res_plot
            
            color = elegant_colors[i % len(elegant_colors)]
            
            lw = 1.8         
            ls = '-'         
            marker = None    
            zorder = 2       
            alpha = 0.85
            
            if any(base in name for base in ["GMRES", "Jacobi", "ILU", "None"]):
                zorder = 1
                lw = 1.2
                alpha = 0.4
            
            is_highlighted = ("PHS" in name) or (highlight_last and i >= len(iterations) - highlight_last)
            
            if is_highlighted:
                lw = 2.8      
                zorder = 10
                marker = 'o'
                alpha = 1.0   
                
            markevery = max(1, len(res_plot) // 10)
            
            if marker:
                ax[1].semilogy(res_plot, label=pname, c=color, linewidth=lw, alpha=alpha,
                               linestyle=ls, marker=marker, markevery=markevery, 
                               markersize=6, zorder=zorder)
            else:
                ax[1].semilogy(res_plot, label=pname, c=color, linewidth=lw, alpha=alpha,
                               linestyle=ls, zorder=zorder)
            
        ax[1].set_xlabel('Iteration')
        ax[1].set_ylabel('Residual')
        ax[1].set_title('Rel. Residual Evolution', pad=15)
        
        if scale_accuracy is not None:
            ax[1].set_ylim(bottom=scale_accuracy, top=None)
        
        ax[1].legend(frameon=True, loc='upper right', fontsize=9, 
                     facecolor='white', framealpha=0.85, edgecolor='#E5E7EB')

        fig_title = self.model_name
        if scale_accuracy is not None:
            fig_title += f" Acc. {scale_accuracy:2.1e}"

        if self.systen_matrix is not None:
            N, _ = self.systen_matrix.shape
            system_size = N*N
            nnz = self.systen_matrix.nnz
            fig_title += f" NNZ: {nnz / system_size * 100:8.7f}%"

        fig.suptitle(fig_title, x=0.05, y=0.98, ha='left', fontweight='bold', fontsize=14)

        plt.tight_layout()

        if file is not None:
            fig.savefig(file, bbox_inches='tight', dpi=600, transparent=True)
        
        plt.show()