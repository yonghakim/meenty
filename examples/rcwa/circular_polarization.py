
import numpy as np
import sys
import os

# Ensure we can import meent
try:
    from meent.on_numpy.mee import MeeNumpy
except ImportError:
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
    from meent.on_numpy.mee import MeeNumpy

def compare_complex_wavelength():
    """
    Compares simulation results between Real and Complex wavelengths.
    This verifies that the complex component is correctly processed by the solver.
    """
    print("=== 1. Comparison: Real vs Complex Wavelength ===")

    # Setup parameters
    n_I = 1.0
    n_II = 1.0
    period = [1000, 1000]
    thickness = [500]
    # Uniform layer but interference condition (slab)
    ucell = np.array([[[1.5, 1.5], [1.5, 1.5]]])

    wavelength_real = 500
    wavelength_complex = 500 + 50j

    # 1. Real Wavelength Run
    mee_real = MeeNumpy(
        wavelength=wavelength_real,
        period=period,
        thickness=thickness,
        ucell=ucell,
        n_top=n_I,
        n_bot=n_II,
        fto=[1, 1],
        phi=0
    )
    res_real = mee_real.conv_solve()
    val_real = res_real.de_ri[1,1]

    # 2. Complex Wavelength Run
    mee_complex = MeeNumpy(
        wavelength=wavelength_complex,
        period=period,
        thickness=thickness,
        ucell=ucell,
        n_top=n_I,
        n_bot=n_II,
        fto=[1, 1],
        phi=0
    )
    res_complex = mee_complex.conv_solve()
    val_complex = res_complex.de_ri[1,1]

    print(f"Result (Real Wavelength):    {val_real:.6f}")
    print(f"Result (Complex Wavelength): {val_complex:.6f}")

    diff = np.abs(val_real - val_complex)
    print(f"Difference: {diff:.6f}")

    if diff > 1e-10:
        print("VERIFIED: Complex wavelength affects the result.")
    else:
        print("WARNING: Complex wavelength did not affect the result (check setup).")

def compare_complex_psi():
    """
    Compares simulation results between Real and Complex psi (polarization angle).
    This verifies that complex polarization states are supported.
    """
    print("\n=== 2. Comparison: Real vs Complex Psi ===")

    n_I = 1.0
    n_II = 1.0
    period = [1000, 1000]
    thickness = [500]
    wavelength = 500

    # Use a birefringent structure (1D grating) so polarization matters
    ucell = np.array([
        [[1.5, 1.0],
         [1.5, 1.0]]
    ])

    # 1. Real Psi (Linear 45 deg)
    psi_real = np.pi/4
    mee_real = MeeNumpy(
        wavelength=wavelength,
        period=period,
        thickness=thickness,
        ucell=ucell,
        n_top=n_I,
        n_bot=n_II,
        fto=[1, 1],
        phi=0,
        psi=psi_real
    )
    res_real = mee_real.conv_solve()
    val_real = res_real.de_ri[1,1]

    # 2. Complex Psi (Elliptical)
    psi_complex = np.pi/4 + 0.5j
    mee_complex = MeeNumpy(
        wavelength=wavelength,
        period=period,
        thickness=thickness,
        ucell=ucell,
        n_top=n_I,
        n_bot=n_II,
        fto=[1, 1],
        phi=0,
        psi=psi_complex
    )
    res_complex = mee_complex.conv_solve()
    val_complex = res_complex.de_ri[1,1]

    print(f"Result (Real Psi):    {val_real:.6f}")
    print(f"Result (Complex Psi): {val_complex:.6f}")

    diff = np.abs(val_real - val_complex)
    print(f"Difference: {diff:.6f}")

    if diff > 1e-10:
        print("VERIFIED: Complex Psi affects the result.")
    else:
        print("WARNING: Complex Psi did not affect the result.")

def calculate_circular_polarization():
    """
    Demonstrates how to calculate Circular Polarization response using Jones Matrix method.
    """
    print("\n=== 3. Circular Polarization Calculation (Jones Matrix) ===")

    # Setup a birefringent structure (1D grating)
    n_I = 1.0
    n_II = 1.0
    period = [1000, 1000]
    wavelength = 500
    thickness = [500]

    # 1D grating in X direction
    ucell = np.array([
        [[1.5, 1.0],
         [1.5, 1.0]]
    ])

    # Run simulation
    # phi=0 ensures we run the solver capable of handling full polarization coupling
    mee = MeeNumpy(
        wavelength=wavelength,
        period=period,
        thickness=thickness,
        ucell=ucell,
        n_top=n_I,
        n_bot=n_II,
        fto=[1, 1],
        phi=0
    )

    res = mee.conv_solve()

    # Extract Jones Matrix elements for 0th order (center)
    # The solver provides TE(s) and TM(p) scattering matrices
    cx, cy = 1, 1

    r_te_te = res.res_te_inc.R_s[cy, cx]
    r_tm_te = res.res_te_inc.R_p[cy, cx]
    r_te_tm = res.res_tm_inc.R_s[cy, cx]
    r_tm_tm = res.res_tm_inc.R_p[cy, cx]

    print("Jones Matrix elements (Reflection):")
    print(f"r_te_te: {r_te_te:.4f}")
    print(f"r_tm_te: {r_tm_te:.4f}")
    print(f"r_te_tm: {r_te_tm:.4f}")
    print(f"r_tm_tm: {r_tm_tm:.4f}")

    # Calculate Circular Polarization Coefficients
    # r_LL = 0.5 * (r_te_te + r_tm_tm + 1j * (r_te_tm - r_tm_te))
    # r_RL = 0.5 * (r_te_te - r_tm_tm + 1j * (r_te_tm + r_tm_te))

    r_LL = 0.5 * (r_te_te + r_tm_tm + 1j * (r_te_tm - r_tm_te))
    r_RL = 0.5 * (r_te_te - r_tm_tm + 1j * (r_te_tm + r_tm_te))

    print(f"\nCircular Polarization Reflection Coefficients:")
    print(f"r_LL (LCP to LCP): {r_LL:.4f}")
    print(f"r_RL (LCP to RCP): {r_RL:.4f}")

    # Reflectivity
    R_LL = np.abs(r_LL)**2
    R_RL = np.abs(r_RL)**2

    print(f"Reflectivity LCP -> LCP: {R_LL:.6f}")
    print(f"Reflectivity LCP -> RCP: {R_RL:.6f}")

if __name__ == "__main__":
    compare_complex_wavelength()
    compare_complex_psi()
    calculate_circular_polarization()
