"""
Example Usage Script

Demonstrates basic usage patterns for the PCOS HPO axis model.

Author: Dipanta Bhattacharyya
"""

import numpy as np
from src.model import create_model, HPOParameters
from src.analysis import StabilityAnalyzer, BifurcationAnalyzer
from src.visualization import HPOVisualizer


def example_basic_simulation():
    """Example 1: Basic simulation and comparison."""
    print("Example 1: Basic Simulation")
    print("-" * 50)
    
    # Create models
    healthy = create_model('healthy')
    pcos = create_model('pcos')
    
    # Get initial conditions
    ic_healthy = healthy.initial_conditions('healthy')
    ic_pcos = pcos.initial_conditions('pcos')
    
    # Visualize
    visualizer = HPOVisualizer()
    visualizer.plot_time_series(
        {'healthy': healthy, 'pcos': pcos},
        {'healthy': ic_healthy, 'pcos': ic_pcos},
        t_span=(0, 100)
    )


def example_stability_analysis():
    """Example 2: Stability analysis."""
    print("\nExample 2: Stability Analysis")
    print("-" * 50)
    
    # Create model
    model = create_model('pcos')
    
    # Analyze
    analyzer = StabilityAnalyzer(model)
    results = analyzer.steady_state_analysis()
    
    if results['converged']:
        print(f"✓ Found steady state")
        print(f"  Stability: {results['classification']}")
        print(f"  LH:FSH ratio: {results['lh_fsh_ratio']:.2f}")
        
        # Visualize eigenvalues
        visualizer = HPOVisualizer()
        visualizer.plot_eigenvalue_spectrum(results['eigenvalues'])


def example_bifurcation():
    """Example 3: Bifurcation analysis."""
    print("\nExample 3: Bifurcation Analysis")
    print("-" * 50)
    
    # Create base model
    model = create_model('healthy')
    
    # Scan insulin parameter
    analyzer = BifurcationAnalyzer(model)
    results = analyzer.parameter_continuation(
        param_name='k_I',
        param_range=np.linspace(0.5, 2.0, 30)
    )
    
    # Visualize
    visualizer = HPOVisualizer()
    visualizer.plot_bifurcation_diagram(results, var_index=3)
    
    # Detect bifurcations
    bifurcations = analyzer.detect_bifurcations(results)
    print(f"Detected {len(bifurcations)} bifurcation(s)")


def example_custom_parameters():
    """Example 4: Custom parameters."""
    print("\nExample 4: Custom Parameters")
    print("-" * 50)
    
    # Create custom parameter set
    custom_params = HPOParameters(
        k_L=2.0,  # Moderately elevated LH
        k_A=1.5,  # Moderately elevated androgens
        eta=0.6   # Moderate FSH suppression
    )
    
    from src.model import HPOModel
    model = HPOModel(custom_params)
    
    # Analyze
    analyzer = StabilityAnalyzer(model)
    ss, converged = analyzer.find_steady_state()
    
    if converged:
        lh_fsh = model.lh_fsh_ratio(ss)
        print(f"LH:FSH ratio: {lh_fsh:.2f}")
        print("This represents an intermediate state between healthy and PCOS")


def example_phase_portrait():
    """Example 5: Phase portrait."""
    print("\nExample 5: Phase Portrait")
    print("-" * 50)
    
    # Create model
    model = create_model('pcos')
    
    # Find steady state
    analyzer = StabilityAnalyzer(model)
    ss, _ = analyzer.find_steady_state()
    
    # Plot
    visualizer = HPOVisualizer()
    visualizer.plot_phase_portrait(
        model,
        model.initial_conditions('pcos'),
        var_indices=(1, 2),  # LH vs FSH
        steady_state=ss,
        title='PCOS: LH vs FSH Phase Portrait'
    )


if __name__ == "__main__":
    print("=" * 60)
    print("PCOS HPO Axis Model - Example Usage")
    print("=" * 60)
    
    # Run examples
    example_basic_simulation()
    # example_stability_analysis()
    # example_bifurcation()
    # example_custom_parameters()
    # example_phase_portrait()
    
    print("\n" + "=" * 60)
    print("Done! Uncomment other examples to try them.")
    print("=" * 60)
