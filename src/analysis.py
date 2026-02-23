"""
Stability and Bifurcation Analysis

Tools for analyzing the dynamical properties of the HPO axis model:
- Steady state computation
- Jacobian analysis
- Linear stability (eigenvalues)
- Bifurcation detection

Author: Dipanta Bhattacharyya
"""

import numpy as np
from scipy.optimize import fsolve, root
from scipy.integrate import odeint
from typing import Tuple, List, Dict, Optional
import warnings

from .model import HPOModel, HPOParameters


class StabilityAnalyzer:
    """
    Analyze stability properties of the HPO axis model.
    """
    
    def __init__(self, model: HPOModel):
        """
        Initialize stability analyzer.
        
        Args:
            model: HPOModel instance to analyze
        """
        self.model = model
        self.epsilon = 1e-6  # For numerical derivatives
        
    def find_steady_state(self, 
                         initial_guess: Optional[np.ndarray] = None,
                         method: str = 'hybr') -> Tuple[np.ndarray, bool]:
        """
        Find steady state (fixed point) of the system.
        
        Args:
            initial_guess: Starting point for solver. If None, uses model defaults.
            method: Root-finding method ('hybr', 'lm', 'broyden1')
            
        Returns:
            Tuple of (steady_state_vector, convergence_success)
        """
        if initial_guess is None:
            initial_guess = self.model.initial_conditions('healthy')
        
        # Define function: we want derivatives = 0
        def f(y):
            return self.model.derivatives(0, y)
        
        try:
            result = root(f, initial_guess, method=method)
            
            # Verify solution (all derivatives should be near zero)
            residual = np.linalg.norm(f(result.x))
            success = result.success and residual < 1e-6
            
            # Ensure positive concentrations (biological constraint)
            if success and np.any(result.x < 0):
                success = False
                
            return result.x, success
            
        except Exception as e:
            warnings.warn(f"Steady state finding failed: {e}")
            return initial_guess, False
    
    def compute_jacobian(self, state: np.ndarray) -> np.ndarray:
        """
        Compute Jacobian matrix at given state using finite differences.
        
        The Jacobian J[i,j] = ∂f_i/∂x_j describes how each derivative
        depends on each state variable.
        
        Args:
            state: State vector at which to compute Jacobian
            
        Returns:
            6x6 Jacobian matrix
        """
        n = len(state)
        jacobian = np.zeros((n, n))
        f0 = self.model.derivatives(0, state)
        
        for j in range(n):
            # Perturb j-th variable
            state_plus = state.copy()
            state_plus[j] += self.epsilon
            f_plus = self.model.derivatives(0, state_plus)
            
            # Finite difference approximation
            jacobian[:, j] = (f_plus - f0) / self.epsilon
            
        return jacobian
    
    def analyze_eigenvalues(self, state: np.ndarray) -> Dict:
        """
        Analyze eigenvalues of the Jacobian at given state.
        
        Stability criterion:
        - All eigenvalues with Re(λ) < 0: stable fixed point
        - Any eigenvalue with Re(λ) > 0: unstable fixed point
        - Eigenvalues on imaginary axis: center/limit cycle
        
        Args:
            state: State vector to analyze
            
        Returns:
            Dictionary with eigenvalue analysis results
        """
        J = self.compute_jacobian(state)
        eigenvalues, eigenvectors = np.linalg.eig(J)
        
        # Separate real and imaginary parts
        real_parts = np.real(eigenvalues)
        imag_parts = np.imag(eigenvalues)
        
        # Determine stability
        max_real = np.max(real_parts)
        is_stable = max_real < -1e-8  # Small tolerance for numerical error
        
        # Classify fixed point
        if is_stable:
            if np.all(np.abs(imag_parts) < 1e-8):
                classification = "Stable node"
            else:
                classification = "Stable spiral"
        else:
            if max_real > 1e-8:
                if np.all(np.abs(imag_parts) < 1e-8):
                    classification = "Unstable node"
                else:
                    classification = "Unstable spiral/focus"
            else:
                classification = "Center (neutral stability)"
        
        return {
            'jacobian': J,
            'eigenvalues': eigenvalues,
            'eigenvectors': eigenvectors,
            'real_parts': real_parts,
            'imag_parts': imag_parts,
            'max_real_part': max_real,
            'is_stable': is_stable,
            'classification': classification
        }
    
    def steady_state_analysis(self, 
                              initial_guess: Optional[np.ndarray] = None) -> Dict:
        """
        Comprehensive steady state and stability analysis.
        
        Args:
            initial_guess: Starting point for steady state search
            
        Returns:
            Dictionary with complete analysis
        """
        # Find steady state
        steady_state, converged = self.find_steady_state(initial_guess)
        
        if not converged:
            warnings.warn("Steady state search did not converge")
            return {
                'converged': False,
                'steady_state': steady_state,
                'message': 'Failed to find steady state'
            }
        
        # Analyze stability at steady state
        stability_info = self.analyze_eigenvalues(steady_state)
        
        # Compute LH:FSH ratio (clinical marker)
        lh_fsh_ratio = self.model.lh_fsh_ratio(steady_state)
        
        return {
            'converged': True,
            'steady_state': steady_state,
            'state_names': self.model.get_state_names(),
            'lh_fsh_ratio': lh_fsh_ratio,
            **stability_info
        }
    
    def lyapunov_exponents_approximate(self, 
                                       initial_state: np.ndarray,
                                       t_max: float = 100.0,
                                       dt: float = 0.1) -> np.ndarray:
        """
        Approximate largest Lyapunov exponent (chaotic behavior indicator).
        
        A positive Lyapunov exponent indicates chaos.
        
        Args:
            initial_state: Initial condition
            t_max: Simulation time
            dt: Time step
            
        Returns:
            Approximate Lyapunov exponent
        """
        t = np.arange(0, t_max, dt)
        
        # Reference trajectory
        traj_ref = odeint(lambda y, t: self.model.derivatives(t, y), 
                          initial_state, t)
        
        # Perturbed trajectory
        perturbed = initial_state + 1e-8 * np.random.randn(len(initial_state))
        traj_pert = odeint(lambda y, t: self.model.derivatives(t, y),
                           perturbed, t)
        
        # Track divergence
        divergence = np.linalg.norm(traj_ref - traj_pert, axis=1)
        divergence = np.maximum(divergence, 1e-10)  # Avoid log(0)
        
        # Lyapunov exponent as average exponential divergence rate
        lyap = np.mean(np.diff(np.log(divergence)) / dt)
        
        return lyap


class BifurcationAnalyzer:
    """
    Perform bifurcation analysis on the HPO model.
    
    Track how steady states and stability change as parameters vary.
    """
    
    def __init__(self, base_model: HPOModel):
        """
        Initialize bifurcation analyzer.
        
        Args:
            base_model: Base HPO model
        """
        self.base_model = base_model
        
    def parameter_continuation(self,
                              param_name: str,
                              param_range: np.ndarray,
                              initial_guess: Optional[np.ndarray] = None) -> Dict:
        """
        Perform parameter continuation to find bifurcations.
        
        Args:
            param_name: Name of parameter to vary (e.g., 'k_I', 'k_A')
            param_range: Array of parameter values to scan
            initial_guess: Initial state for first steady state search
            
        Returns:
            Dictionary with steady states and stability across parameter range
        """
        if initial_guess is None:
            initial_guess = self.base_model.initial_conditions('healthy')
        
        results = {
            'param_name': param_name,
            'param_values': param_range,
            'steady_states': [],
            'eigenvalues': [],
            'stability': [],
            'lh_fsh_ratios': [],
            'converged': []
        }
        
        current_guess = initial_guess.copy()
        
        for param_val in param_range:
            # Create model with updated parameter
            params = self.base_model.params.to_dict()
            params[param_name] = param_val
            model = HPOModel(HPOParameters(**params))
            
            # Analyze this parameter value
            analyzer = StabilityAnalyzer(model)
            steady_state, converged = analyzer.find_steady_state(current_guess)
            
            results['converged'].append(converged)
            results['steady_states'].append(steady_state)
            
            if converged:
                # Use this as next initial guess (continuation)
                current_guess = steady_state
                
                # Stability analysis
                eig_info = analyzer.analyze_eigenvalues(steady_state)
                results['eigenvalues'].append(eig_info['eigenvalues'])
                results['stability'].append(eig_info['is_stable'])
                results['lh_fsh_ratios'].append(model.lh_fsh_ratio(steady_state))
            else:
                results['eigenvalues'].append(None)
                results['stability'].append(None)
                results['lh_fsh_ratios'].append(None)
        
        # Convert lists to arrays where possible
        results['steady_states'] = np.array(results['steady_states'])
        results['lh_fsh_ratios'] = np.array(results['lh_fsh_ratios'])
        
        return results
    
    def detect_bifurcations(self, continuation_results: Dict) -> List[Dict]:
        """
        Detect bifurcation points from continuation results.
        
        Looks for:
        - Changes in stability (eigenvalue crossing imaginary axis)
        - Sudden jumps in steady state values
        
        Args:
            continuation_results: Output from parameter_continuation
            
        Returns:
            List of detected bifurcation points
        """
        bifurcations = []
        stability = continuation_results['stability']
        param_vals = continuation_results['param_values']
        
        # Detect stability changes
        for i in range(1, len(stability)):
            if stability[i-1] is not None and stability[i] is not None:
                if stability[i-1] != stability[i]:
                    bifurcations.append({
                        'type': 'stability_change',
                        'index': i,
                        'param_value': param_vals[i],
                        'from_stable': stability[i-1],
                        'to_stable': stability[i]
                    })
        
        return bifurcations


class SensitivityAnalyzer:
    """
    Parameter sensitivity analysis using local methods.
    """
    
    def __init__(self, model: HPOModel):
        """
        Initialize sensitivity analyzer.
        
        Args:
            model: HPO model to analyze
        """
        self.model = model
        
    def local_sensitivity(self,
                         steady_state: np.ndarray,
                         parameter_perturbation: float = 0.01) -> Dict:
        """
        Compute local sensitivity of steady state to parameter changes.
        
        S_ij = (∂x_i / ∂p_j) * (p_j / x_i) - normalized sensitivity
        
        Args:
            steady_state: Steady state to analyze
            parameter_perturbation: Relative perturbation size (default 1%)
            
        Returns:
            Dictionary with sensitivity matrices
        """
        param_dict = self.model.params.to_dict()
        param_names = list(param_dict.keys())
        n_params = len(param_names)
        n_states = len(steady_state)
        
        sensitivity_matrix = np.zeros((n_states, n_params))
        
        for j, param_name in enumerate(param_names):
            # Perturb parameter
            base_val = param_dict[param_name]
            perturbed_val = base_val * (1 + parameter_perturbation)
            
            # Create perturbed model
            perturbed_params = param_dict.copy()
            perturbed_params[param_name] = perturbed_val
            perturbed_model = HPOModel(HPOParameters(**perturbed_params))
            
            # Find perturbed steady state
            analyzer = StabilityAnalyzer(perturbed_model)
            perturbed_ss, converged = analyzer.find_steady_state(steady_state)
            
            if converged:
                # Normalized sensitivity
                for i in range(n_states):
                    if steady_state[i] > 1e-10:
                        sensitivity_matrix[i, j] = (
                            (perturbed_ss[i] - steady_state[i]) / 
                            (perturbed_val - base_val) * 
                            (base_val / steady_state[i])
                        )
        
        return {
            'sensitivity_matrix': sensitivity_matrix,
            'parameter_names': param_names,
            'state_names': self.model.get_state_names()
        }
