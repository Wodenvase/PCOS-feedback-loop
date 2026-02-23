"""
Visualization Module

Create publication-quality figures for HPO axis analysis:
- Time series dynamics
- Phase portraits
- Bifurcation diagrams
- Sensitivity heatmaps
- Eigenvalue spectra

Author: Dipanta Bhattacharyya
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.integrate import solve_ivp
from typing import Optional, Tuple, List
import warnings

from .model import HPOModel, HPOParameters
from .analysis import StabilityAnalyzer, BifurcationAnalyzer

# Set publication-quality style
sns.set_context("paper", font_scale=1.3)
sns.set_style("whitegrid")


class HPOVisualizer:
    """
    Visualization tools for HPO axis model analysis.
    """
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize visualizer.
        
        Args:
            figsize: Default figure size
        """
        self.figsize = figsize
        self.colors = {
            'healthy': '#2E86AB',
            'pcos': '#A23B72',
            'GnRH': '#264653',
            'LH': '#2A9D8F',
            'FSH': '#E9C46A',
            'Androgen': '#F4A261',
            'Oestrogen': '#E76F51',
            'Insulin': '#8B4513'
        }
        
    def simulate_trajectory(self,
                          model: HPOModel,
                          initial_state: np.ndarray,
                          t_span: Tuple[float, float] = (0, 100),
                          n_points: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate model trajectory.
        
        Args:
            model: HPO model
            initial_state: Initial conditions
            t_span: Time span (start, end)
            n_points: Number of time points
            
        Returns:
            Tuple of (time_array, state_trajectories)
        """
        t_eval = np.linspace(t_span[0], t_span[1], n_points)
        
        solution = solve_ivp(
            lambda t, y: model.derivatives(t, y),
            t_span,
            initial_state,
            t_eval=t_eval,
            method='LSODA',
            rtol=1e-8,
            atol=1e-10
        )
        
        return solution.t, solution.y
    
    def plot_time_series(self,
                        models: dict,
                        initial_conditions: dict,
                        t_span: Tuple[float, float] = (0, 100),
                        save_path: Optional[str] = None):
        """
        Plot time series comparison between healthy and PCOS states.
        
        Args:
            models: Dict of {'healthy': model1, 'pcos': model2}
            initial_conditions: Dict of {'healthy': ic1, 'pcos': ic2}
            t_span: Time span
            save_path: Path to save figure (optional)
        """
        fig, axes = plt.subplots(3, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        state_names = ['GnRH', 'LH', 'FSH', 'Androgen', 'Oestrogen', 'Insulin']
        
        for condition, model in models.items():
            t, states = self.simulate_trajectory(
                model, 
                initial_conditions[condition],
                t_span
            )
            
            color = self.colors[condition]
            label = condition.capitalize()
            
            for i, (ax, name) in enumerate(zip(axes, state_names)):
                ax.plot(t, states[i, :], label=label, color=color, 
                       linewidth=2, alpha=0.8)
                ax.set_xlabel('Time (arbitrary units)', fontsize=11)
                ax.set_ylabel(f'{name} Concentration', fontsize=11)
                ax.set_title(name, fontweight='bold', fontsize=12)
                ax.legend(loc='best', fontsize=10)
                ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Time series saved to {save_path}")
        
        plt.show()
    
    def plot_phase_portrait(self,
                           model: HPOModel,
                           initial_state: np.ndarray,
                           var_indices: Tuple[int, int] = (1, 2),
                           t_span: Tuple[float, float] = (0, 100),
                           steady_state: Optional[np.ndarray] = None,
                           title: str = 'Phase Portrait',
                           save_path: Optional[str] = None):
        """
        Plot 2D phase portrait.
        
        Args:
            model: HPO model
            initial_state: Initial conditions
            var_indices: Indices of variables to plot (default: LH vs FSH)
            t_span: Time span
            steady_state: If provided, mark on plot
            title: Plot title
            save_path: Path to save figure
        """
        state_names = model.get_state_names()
        
        t, states = self.simulate_trajectory(model, initial_state, t_span)
        
        fig, ax = plt.subplots(figsize=(8, 8))
        
        i, j = var_indices
        x, y = states[i, :], states[j, :]
        
        # Plot trajectory with color gradient (time evolution)
        points = np.array([x, y]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        
        from matplotlib.collections import LineCollection
        norm = plt.Normalize(t.min(), t.max())
        lc = LineCollection(segments, cmap='viridis', norm=norm, linewidth=2)
        lc.set_array(t)
        
        line = ax.add_collection(lc)
        fig.colorbar(line, ax=ax, label='Time')
        
        # Mark initial point
        ax.scatter(x[0], y[0], c='green', s=100, marker='o', 
                  label='Initial', zorder=5, edgecolors='black', linewidth=1.5)
        
        # Mark steady state if provided
        if steady_state is not None:
            ax.scatter(steady_state[i], steady_state[j], c='red', s=150, 
                      marker='*', label='Steady State', zorder=5, 
                      edgecolors='black', linewidth=1.5)
        
        ax.set_xlabel(state_names[i], fontsize=13, fontweight='bold')
        ax.set_ylabel(state_names[j], fontsize=13, fontweight='bold')
        ax.set_title(title, fontsize=15, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Phase portrait saved to {save_path}")
        
        plt.show()
    
    def plot_bifurcation_diagram(self,
                                bifurcation_results: dict,
                                var_index: int = 3,
                                save_path: Optional[str] = None):
        """
        Plot bifurcation diagram showing steady states vs parameter.
        
        Args:
            bifurcation_results: Output from BifurcationAnalyzer
            var_index: Index of variable to plot (default: 3 = Androgen)
            save_path: Path to save figure
        """
        param_name = bifurcation_results['param_name']
        param_vals = bifurcation_results['param_values']
        steady_states = bifurcation_results['steady_states']
        stability = bifurcation_results['stability']
        state_names = ['GnRH', 'LH', 'FSH', 'Androgen', 'Oestrogen', 'Insulin']
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Separate stable and unstable branches
        stable_vals, stable_states = [], []
        unstable_vals, unstable_states = [], []
        
        for i, (pval, ss, stable) in enumerate(zip(param_vals, steady_states, stability)):
            if stable is not None:
                if stable:
                    stable_vals.append(pval)
                    stable_states.append(ss[var_index])
                else:
                    unstable_vals.append(pval)
                    unstable_states.append(ss[var_index])
        
        # Plot branches
        if stable_vals:
            ax.plot(stable_vals, stable_states, 'o-', color='#2E86AB',
                   linewidth=2.5, markersize=4, label='Stable', alpha=0.8)
        
        if unstable_vals:
            ax.plot(unstable_vals, unstable_states, 'o--', color='#E76F51',
                   linewidth=2.5, markersize=4, label='Unstable', alpha=0.8)
        
        ax.set_xlabel(f'Parameter: {param_name}', fontsize=13, fontweight='bold')
        ax.set_ylabel(f'{state_names[var_index]} Steady State', 
                     fontsize=13, fontweight='bold')
        ax.set_title(f'Bifurcation Diagram: {state_names[var_index]} vs {param_name}',
                    fontsize=15, fontweight='bold')
        ax.legend(fontsize=12)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Bifurcation diagram saved to {save_path}")
        
        plt.show()
    
    def plot_eigenvalue_spectrum(self,
                                eigenvalues: np.ndarray,
                                title: str = 'Eigenvalue Spectrum',
                                save_path: Optional[str] = None):
        """
        Plot eigenvalue spectrum in complex plane.
        
        Args:
            eigenvalues: Array of complex eigenvalues
            title: Plot title
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=(8, 8))
        
        real_parts = np.real(eigenvalues)
        imag_parts = np.imag(eigenvalues)
        
        # Plot eigenvalues
        ax.scatter(real_parts, imag_parts, s=150, c='#2E86AB', 
                  marker='o', edgecolors='black', linewidth=2, alpha=0.7)
        
        # Draw stability boundary (imaginary axis)
        y_lim = ax.get_ylim()
        ax.axvline(x=0, color='red', linestyle='--', linewidth=2, 
                  label='Stability Boundary', alpha=0.7)
        
        # Shade stable region
        ax.axvspan(ax.get_xlim()[0], 0, alpha=0.1, color='green', 
                  label='Stable (Re < 0)')
        ax.axvspan(0, ax.get_xlim()[1], alpha=0.1, color='red', 
                  label='Unstable (Re > 0)')
        
        ax.set_xlabel('Real Part', fontsize=13, fontweight='bold')
        ax.set_ylabel('Imaginary Part', fontsize=13, fontweight='bold')
        ax.set_title(title, fontsize=15, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        ax.axhline(y=0, color='black', linewidth=0.5, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Eigenvalue spectrum saved to {save_path}")
        
        plt.show()
    
    def plot_sensitivity_heatmap(self,
                                sensitivity_matrix: np.ndarray,
                                state_names: List[str],
                                param_names: List[str],
                                title: str = 'Parameter Sensitivity',
                                save_path: Optional[str] = None):
        """
        Plot sensitivity matrix as heatmap.
        
        Args:
            sensitivity_matrix: Sensitivity matrix (states x parameters)
            state_names: Names of state variables
            param_names: Names of parameters
            title: Plot title
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Clean state names (remove parentheses for display)
        clean_state_names = [name.split('(')[0].strip() for name in state_names]
        
        sns.heatmap(sensitivity_matrix, 
                   xticklabels=param_names,
                   yticklabels=clean_state_names,
                   cmap='RdBu_r',
                   center=0,
                   annot=True,
                   fmt='.2f',
                   cbar_kws={'label': 'Normalized Sensitivity'},
                   linewidths=0.5,
                   ax=ax)
        
        ax.set_title(title, fontsize=15, fontweight='bold', pad=20)
        ax.set_xlabel('Parameters', fontsize=13, fontweight='bold')
        ax.set_ylabel('State Variables', fontsize=13, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Sensitivity heatmap saved to {save_path}")
        
        plt.show()
    
    def plot_lh_fsh_ratio_comparison(self,
                                     models: dict,
                                     initial_conditions: dict,
                                     t_span: Tuple[float, float] = (0, 100),
                                     save_path: Optional[str] = None):
        """
        Plot LH:FSH ratio over time (key PCOS diagnostic).
        
        Args:
            models: Dict of models
            initial_conditions: Dict of initial conditions
            t_span: Time span
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for condition, model in models.items():
            t, states = self.simulate_trajectory(
                model,
                initial_conditions[condition],
                t_span
            )
            
            # Compute LH:FSH ratio
            lh_fsh_ratio = states[1, :] / (states[2, :] + 1e-10)
            
            color = self.colors[condition]
            label = condition.capitalize()
            
            ax.plot(t, lh_fsh_ratio, label=label, color=color, 
                   linewidth=2.5, alpha=0.8)
        
        # Mark diagnostic threshold (LH:FSH > 2 suggests PCOS)
        ax.axhline(y=2.0, color='red', linestyle='--', linewidth=2,
                  label='Diagnostic Threshold (2.0)', alpha=0.7)
        
        ax.set_xlabel('Time (arbitrary units)', fontsize=13, fontweight='bold')
        ax.set_ylabel('LH:FSH Ratio', fontsize=13, fontweight='bold')
        ax.set_title('LH:FSH Ratio Over Time', fontsize=15, fontweight='bold')
        ax.legend(fontsize=12)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"LH:FSH ratio plot saved to {save_path}")
        
        plt.show()
