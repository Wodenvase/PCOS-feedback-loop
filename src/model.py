"""
HPO Axis Model Core

Implements the nonlinear differential equations governing the 
Hypothalamic-Pituitary-Ovarian axis feedback loops in PCOS.

Model Variables:
    G(t) - GnRH pulse drive (mean-field)
    L(t) - LH concentration
    F(t) - FSH concentration
    A(t) - Androgen level
    E(t) - Oestrogen level
    I(t) - Insulin concentration (metabolic coupling)

Author: Dipanta Bhattacharyya
"""

import numpy as np
from typing import Dict, Tuple, Callable
from dataclasses import dataclass, field


@dataclass
class HPOParameters:
    """
    Parameters for the HPO axis model.
    
    All parameters are dimensionless or in arbitrary units consistent
    with the mean-field approximation of the hormonal dynamics.
    """
    
    # GnRH dynamics
    k_G: float = 1.0        # Basal GnRH production
    alpha_E: float = 0.5    # Oestrogen feedback strength
    alpha_A: float = 0.3    # Androgen feedback strength
    gamma: float = 0.8      # GnRH degradation
    
    # LH dynamics
    k_L: float = 1.5        # LH response to GnRH
    beta_L: float = 0.7     # LH clearance
    
    # FSH dynamics
    k_F: float = 1.2        # FSH response to GnRH
    eta: float = 0.4        # Androgen suppression of FSH
    beta_F: float = 0.6     # FSH clearance
    
    # Androgen dynamics
    k_A: float = 1.0        # LH-driven androgen synthesis
    k_AI: float = 0.3       # Insulin-amplified androgen production
    beta_A: float = 0.5     # Androgen clearance
    
    # Oestrogen dynamics
    k_E: float = 0.8        # FSH-driven oestrogen synthesis
    beta_E: float = 0.6     # Oestrogen clearance
    
    # Insulin dynamics
    k_I: float = 1.0        # Basal insulin production
    beta_I: float = 0.5     # Insulin clearance
    
    def to_dict(self) -> Dict[str, float]:
        """Convert parameters to dictionary."""
        return {
            'k_G': self.k_G, 'alpha_E': self.alpha_E, 'alpha_A': self.alpha_A,
            'gamma': self.gamma, 'k_L': self.k_L, 'beta_L': self.beta_L,
            'k_F': self.k_F, 'eta': self.eta, 'beta_F': self.beta_F,
            'k_A': self.k_A, 'k_AI': self.k_AI, 'beta_A': self.beta_A,
            'k_E': self.k_E, 'beta_E': self.beta_E, 'k_I': self.k_I,
            'beta_I': self.beta_I
        }
    
    @classmethod
    def healthy(cls) -> 'HPOParameters':
        """Return parameters for healthy ovulatory state."""
        return cls()
    
    @classmethod
    def pcos(cls) -> 'HPOParameters':
        """
        Return parameters for PCOS-like hyperandrogenic state.
        
        Key pathological changes:
        - Increased LH response (↑ k_L)
        - Enhanced androgen production (↑ k_A, ↑ k_AI)
        - Stronger FSH suppression (↑ eta)
        - Insulin resistance compensation (↑ k_I)
        """
        return cls(
            k_G=1.2,        # Increased GnRH pulse frequency
            alpha_E=0.4,    # Reduced oestrogen feedback
            alpha_A=0.2,    # Reduced androgen feedback
            gamma=0.8,
            k_L=2.5,        # Elevated LH → high LH:FSH ratio
            beta_L=0.7,
            k_F=1.0,        # Normal FSH response
            eta=0.8,        # Strong androgen suppression of FSH
            beta_F=0.6,
            k_A=1.8,        # Excess androgen production
            k_AI=0.6,       # Insulin amplification
            beta_A=0.5,
            k_E=0.6,        # Reduced oestrogen (arrested follicles)
            beta_E=0.6,
            k_I=1.5,        # Compensatory hyperinsulinemia
            beta_I=0.4
        )


class HPOModel:
    """
    Hypothalamic-Pituitary-Ovarian Axis Model.
    
    Implements a 6-variable nonlinear dynamical system modeling
    hormonal feedback loops in reproductive neuroendocrinology.
    """
    
    def __init__(self, params: HPOParameters = None):
        """
        Initialize the HPO model.
        
        Args:
            params: Model parameters. Defaults to healthy state.
        """
        self.params = params if params is not None else HPOParameters.healthy()
        
    def derivatives(self, t: float, y: np.ndarray) -> np.ndarray:
        """
        Compute derivatives for the HPO system.
        
        Args:
            t: Time (not explicitly used, system is autonomous)
            y: State vector [G, L, F, A, E, I]
            
        Returns:
            Array of derivatives [dG/dt, dL/dt, dF/dt, dA/dt, dE/dt, dI/dt]
        """
        G, L, F, A, E, I = y
        p = self.params
        
        # GnRH regulation (negative feedback from oestrogen & androgens)
        dG_dt = p.k_G - p.alpha_E * E - p.alpha_A * A - p.gamma * G
        
        # LH production (stimulated by GnRH)
        dL_dt = p.k_L * G - p.beta_L * L
        
        # FSH production (stimulated by GnRH, suppressed by androgens)
        dF_dt = (p.k_F * G) / (1 + p.eta * A) - p.beta_F * F
        
        # Androgen synthesis (LH-driven, insulin-amplified)
        dA_dt = p.k_A * L + p.k_AI * I - p.beta_A * A
        
        # Oestrogen synthesis (FSH-driven)
        dE_dt = p.k_E * F - p.beta_E * E
        
        # Insulin dynamics (simplified)
        dI_dt = p.k_I - p.beta_I * I
        
        return np.array([dG_dt, dL_dt, dF_dt, dA_dt, dE_dt, dI_dt])
    
    def initial_conditions(self, condition: str = 'healthy') -> np.ndarray:
        """
        Get initial conditions for simulation.
        
        Args:
            condition: 'healthy', 'pcos', or 'perturbed'
            
        Returns:
            Initial state vector [G, L, F, A, E, I]
        """
        if condition == 'healthy':
            # Normal ovulatory state with balanced hormones
            return np.array([1.0, 1.5, 1.5, 0.5, 1.0, 1.0])
        
        elif condition == 'pcos':
            # Hyperandrogenic state with elevated LH:FSH
            return np.array([1.2, 2.5, 1.0, 1.5, 0.6, 1.8])
        
        elif condition == 'perturbed':
            # Small perturbation for stability testing
            return np.array([1.1, 1.6, 1.4, 0.6, 1.1, 1.05])
        
        else:
            raise ValueError(f"Unknown condition: {condition}")
    
    def lh_fsh_ratio(self, y: np.ndarray) -> float:
        """
        Compute LH:FSH ratio, a key diagnostic marker in PCOS.
        
        Args:
            y: State vector [G, L, F, A, E, I]
            
        Returns:
            LH:FSH ratio
        """
        _, L, F, _, _, _ = y
        return L / (F + 1e-10)  # Add small epsilon to avoid division by zero
    
    def get_state_names(self) -> list:
        """Return variable names for the state vector."""
        return ['GnRH (G)', 'LH (L)', 'FSH (F)', 
                'Androgen (A)', 'Oestrogen (E)', 'Insulin (I)']
    
    def __repr__(self) -> str:
        return f"HPOModel(params={self.params})"


def create_model(condition: str = 'healthy') -> HPOModel:
    """
    Factory function to create HPO model.
    
    Args:
        condition: 'healthy' or 'pcos'
        
    Returns:
        Configured HPOModel instance
    """
    if condition == 'healthy':
        params = HPOParameters.healthy()
    elif condition == 'pcos':
        params = HPOParameters.pcos()
    else:
        raise ValueError(f"Unknown condition: {condition}")
    
    return HPOModel(params)
