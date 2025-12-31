
import numpy as np
import sys
import os

# Ensure we can import meent
try:
    from meent.on_numpy.mee import MeeNumpy
except ImportError:
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
    from meent.on_numpy.mee import MeeNumpy

def demonstrate_complex_wavelength():
    """
    Demonstrates that the solver supports complex wavelength inputs.
    Complex wavelength typically implies a lossy medium or complex frequency.
    """
    print("=== 1. Demonstrating Complex Wavelength Support ===")

    # Setup parameters
    n_I = 1.0
    n_II = 1.0
    period = [1000, 1000]
    thickness = [500]
    ucell = np.array([[[1.5, 1.5], [1.5, 1.5]]]) # Uniform layer n=1.5

    wavelength_complex = 500 + 50j

    print(f"Running simulation with complex wavelength: {wavelength_complex}")

    mee = MeeNumpy(
        wavelength=wavelength_complex,
        period=period,
        thickness=thickness,
        ucell=ucell,
        n_top=n_I,
        n_bot=n_II,
        fto=[1, 1],
        phi=0 # Force conical/2D mode to ensure general handling
    )

    try:
        res = mee.conv_solve()
        print("Simulation successful.")
        print(f"Calculated Reflection (de_ri): {res.de_ri[1,1]}") # Center order
    except Exception as e:
        print(f"Simulation failed: {e}")

def calculate_circular_polarization():
    """
    Demonstrates how to calculate Circular Polarization response.
    Circular polarization is achieved by combining the results from TE and TM incidence.
    """
    print("\n=== 2. Demonstrating Circular Polarization Calculation ===")

    # Setup a structure (e.g., a simple grating or anisotropic layer)
    # Here we use a simple 1D grating in 2D mode
    n_I = 1.0
    n_II = 1.0
    period = [1000, 1000]
    wavelength = 500
    thickness = [500]

    # Create a 1D grating pattern in X direction
    # Layer 1: [1.5, 1.0] repeated in Y
    ucell = np.array([
        [[1.5, 1.0],
         [1.5, 1.0]]
    ])

    print("Running simulation for TE and TM incidence...")

    # Note: We must ensure we get both TE and TM responses.
    # Setting phi=0 or using a 2D/Conical mode ensures 'res_te_inc' and 'res_tm_inc' are computed.
    mee = MeeNumpy(
        wavelength=wavelength,
        period=period,
        thickness=thickness,
        ucell=ucell,
        n_top=n_I,
        n_bot=n_II,
        fto=[1, 1],
        phi=0 # Explicitly set phi to trigger general conical/2D solver
    )

    res = mee.conv_solve()

    # Extract Reflection Matrices for TE (s) and TM (p) incidence
    # The solver returns:
    # res.res_te_inc.R_s  (TE_out / TE_in)  -> r_ss
    # res.res_te_inc.R_p  (TM_out / TE_in)  -> r_ps
    # res.res_tm_inc.R_s  (TE_out / TM_in)  -> r_sp
    # res.res_tm_inc.R_p  (TM_out / TM_in)  -> r_pp

    # We want to construct the Jones Matrix for reflection:
    # J_r = [[r_ss, r_sp],
    #        [r_ps, r_pp]]
    # Note: Axes definition matters. Usually TE is along Y (s-pol) and TM is along X (p-pol) for normal incidence theta=0, phi=0?
    # Let's assume standard convention: s is perpendicular to plane of incidence.

    # For normal incidence (theta=0), the plane of incidence is undefined,
    # but the code likely defaults to s along Y and p along X (or vice-versa).
    # From code inspection:
    # TE incidence (psi=pi/2) -> Ex=-1, Ey=0 (if row1=Ex).
    # TM incidence (psi=0)    -> Ex=0, Ey=1 (if row2=Ey).
    # This suggests TE is X-polarized and TM is Y-polarized in the code's internal basis for theta=0.

    # Let's denote basis as H (Horizontal/TE?) and V (Vertical/TM?).

    # Let's extract the coefficients for the 0th order (center)
    # The arrays are (2*fto+1, 2*fto+1) or similar.
    cx, cy = 1, 1 # Center index for fto=[1,1] (size 3x3)

    r_te_te = res.res_te_inc.R_s[cy, cx] # Input TE, Output TE
    r_tm_te = res.res_te_inc.R_p[cy, cx] # Input TE, Output TM
    r_te_tm = res.res_tm_inc.R_s[cy, cx] # Input TM, Output TE
    r_tm_tm = res.res_tm_inc.R_p[cy, cx] # Input TM, Output TM

    print("Jones Matrix elements (Reflection):")
    print(f"r_te_te: {r_te_te}")
    print(f"r_tm_te: {r_tm_te}")
    print(f"r_te_tm: {r_te_tm}")
    print(f"r_tm_tm: {r_tm_tm}")

    # Calculate Circular Polarization Response
    # LCP = 1/sqrt(2) * (TE + i*TM)  (assuming basis)
    # RCP = 1/sqrt(2) * (TE - i*TM)

    # Reflection for LCP incidence:
    # E_L_in = 1/sqrt(2) * (E_TE + i*E_TM)
    # E_out = r_te_te * E_TE_in + r_tm_te * E_TE_in (converted to TM) + ...
    # E_out = (r_te_te * 1 + r_te_tm * i) * u_TE + (r_tm_te * 1 + r_tm_tm * i) * u_TM

    # Project E_out onto LCP and RCP:
    # r_LL = <LCP|E_out> = 1/sqrt(2) * (1 - i*j) ... dot product?
    # <L| = 1/sqrt(2) * (u_TE - i*u_TM) (Conjugate transpose of LCP vector)

    # r_LL = 0.5 * ( (r_te_te + i*r_te_tm) - i*(r_tm_te + i*r_tm_tm) )
    #      = 0.5 * ( r_te_te + i*r_te_tm - i*r_tm_te + r_tm_tm )

    # r_RL = <R|E_out> = 1/sqrt(2) * (u_TE + i*u_TM) . E_out
    #      = 0.5 * ( (r_te_te + i*r_te_tm) + i*(r_tm_te + i*r_tm_tm) )
    #      = 0.5 * ( r_te_te + i*r_te_tm + i*r_tm_te - r_tm_tm )

    r_LL = 0.5 * (r_te_te + r_tm_tm + 1j * (r_te_tm - r_tm_te))
    r_RL = 0.5 * (r_te_te - r_tm_tm + 1j * (r_te_tm + r_tm_te))

    print(f"\nCircular Polarization Reflection Coefficients:")
    print(f"r_LL (LCP to LCP): {r_LL}")
    print(f"r_RL (LCP to RCP): {r_RL}")

    # Reflectivity
    R_LL = np.abs(r_LL)**2
    R_RL = np.abs(r_RL)**2

    print(f"Reflectivity LCP -> LCP: {R_LL}")
    print(f"Reflectivity LCP -> RCP: {R_RL}")

if __name__ == "__main__":
    demonstrate_complex_wavelength()
    calculate_circular_polarization()
