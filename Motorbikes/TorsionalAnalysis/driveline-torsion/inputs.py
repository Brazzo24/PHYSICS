"""
inputs.py - all inputs of the 1D torsional driveline model.

Data source: Excel sheet "1D-Torsional System" (OneNote tab "Torsional Vibration Measurement AM63 2").
Every value marked  # EST  is an assumption and has to be replaced / confirmed.

Units: SI (kg m^2, N m/rad, N m s/rad, rad, s). The sheet values are copied in SI (first column).
"""
import numpy as np

# --------------------------------------------------------------------------------------------
# 1) Inertias  (node id = list index + 1)                                            [kg m^2]
# --------------------------------------------------------------------------------------------
NODES = [
    # name                      J [kg m^2]
    ("End_Segment1",            1.59e-06),   # 1
    ("Generator",               3.01e-03),   # 2
    ("Valvetrain",              1.28e-04),   # 3
    ("Segment3-MainJournal1",   5.18e-05),   # 4
    ("MainJournal1",            1.02e-03),   # 5
    ("CrankPin1",               1.24e-03),   # 6
    ("CrankPin2",               1.22e-03),   # 7
    ("MainJournal2",            1.96e-03),   # 8
    ("CrankPin3",               1.22e-03),   # 9
    ("CrankPin4",               1.22e-03),   # 10
    ("MainJournal3",            1.00e-03),   # 11
    ("MainJournal3-Segment4",   1.77e-05),   # 12
    ("Primary",                 5.46e-05),   # 13
    ("Segment5_End",            2.77e-06),   # 14
    ("CRCS",                    3.95e-04),   # 15
    ("Primary_Gear",            7.92e-04),   # 16
    ("Clutch_PD",               1.02e-03),   # 17
    ("ClutchPackage",           1.42e-03),   # 18
    ("PrimaryShaft",            1.12e-04),   # 19
    ("SecondaryShaft",          1.22e-03),   # 20
    ("Sprock_HUB",              1.35e-03),   # 21
    ("Wheel",                   2.73e-01),   # 22
    ("Generic",                 2.69e+01),   # 23
]

# --------------------------------------------------------------------------------------------
# 2) Elements  i -> i+1   (stiffness from the sheet, damping ratio = assumption)
#    c = 2*zeta*sqrt(k*Jeff)                                                              # EST
#    ref "L" (local):  Jeff from the two inertias the element connects  -> stiff shaft sections
#    ref "S" (system): Jeff from ALL inertia up- and downstream (two-mass equivalent) -> soft
#                      elements, so zeta is roughly the damping ratio of the mode they govern
# --------------------------------------------------------------------------------------------
ELEMENTS = [
    # name                  a   b   k [Nm/rad]  zeta  ref   # EST zeta
    ("Segment1",            1,  2,  8.16e+04,   0.02, "L"),
    ("Segment2",            2,  3,  9.48e+04,   0.02, "L"),
    ("Segment3",            3,  4,  5.16e+06,   0.02, "L"),
    ("Half_MainJournal1",   4,  5,  2.12e+06,   0.02, "L"),
    ("Web1",                5,  6,  4.81e+05,   0.02, "L"),
    ("CrankPin1-CrankPin2", 6,  7,  4.64e+05,   0.02, "L"),
    ("Web2",                7,  8,  4.81e+05,   0.02, "L"),
    ("Web3",                8,  9,  4.81e+05,   0.02, "L"),
    ("CrankPin3-CrankPin4", 9,  10, 4.64e+05,   0.02, "L"),
    ("Web4",                10, 11, 4.81e+05,   0.02, "L"),
    ("Half_MainJournal3",   11, 12, 1.92e+06,   0.02, "L"),
    ("Segment4",            12, 13, 1.24e+06,   0.02, "L"),
    ("Segment5",            13, 14, 9.87e+05,   0.02, "L"),
    ("RotSD1",              14, 15, 2.38e+05,   0.03, "L"),
    ("RotSD2",              15, 16, 1.62e+05,   0.03, "L"),
    ("Primary_Damper",      16, 17, 1.11e+03,   0.05, "S"),   # soft: spring/rubber damper in primary gear
    ("Disc_Package",        17, 18, 1.10e+05,   0.05, "L"),
    ("Clutch_to_Primary",   18, 19, 1.10e+05,   0.05, "L"),
    ("RotSD3",              19, 20, 2.72e+04,   0.03, "L"),
    ("Chain",               20, 21, 4.97e+03,   0.03, "L"),
    ("RWD1",                21, 22, 7.73e+02,   0.10, "S"),   # soft: rear wheel cush drive
    ("Tyre_to_Ground",      22, 23, 8.57e+02,   0.20, "S"),   # soft: tyre / roller contact
]

# --------------------------------------------------------------------------------------------
# 3) Speed ratios  n_i = omega_i / omega_crank  -> reduction to crank:  J*n^2, k*n^2
#    The sheet has no ratio column, so by default the values are taken as ALREADY REDUCED
#    to the crank (n = 1 everywhere). If they are physical values per shaft, fill in the ratios
#    (sign is irrelevant for the dynamics: a counter-rotating shaft, e.g. CRCS, has n<0).
#    ELEMENT_RATIO: ratio of the shaft on which the element stiffness was determined
#    (None -> ratio of its input node a).
# --------------------------------------------------------------------------------------------
NODE_RATIO = np.ones(len(NODES))
ELEMENT_RATIO = [None] * len(ELEMENTS)

# Example for physical (non-reduced) data, NOT used by default:      # EST
#   i_prim = 1.9, i_gear = 1.0 (top), i_final = 2.6
#   NODE_RATIO[16:19] = 1/i_prim ; NODE_RATIO[19:21] = 1/(i_prim*i_gear) ; NODE_RATIO[21:] = 1/(i_prim*i_gear*i_final)

# Additional absolute damping node -> ground (bearings, windage, pumping)      [Nm s/rad]  # EST
NODE_DAMPING = np.zeros(len(NODES))

# --------------------------------------------------------------------------------------------
# 4) Nonlinear characteristics of the soft elements (transient only; modal uses the linear k)
#    Free play +-lash, then linear k, then an end stop (stiffness k_stop) beyond +-phi_stop.
#    Deflection referred to the crank (same coordinates as the model).                # EST all
# --------------------------------------------------------------------------------------------
NONLINEAR = {
    "Primary_Damper": dict(lash=np.deg2rad(0.2), phi_stop=np.deg2rad(8.0),  k_stop=50 * 1.11e3),
    "RWD1":           dict(lash=np.deg2rad(1.0), phi_stop=np.deg2rad(12.0), k_stop=20 * 7.73e2),
}

# --------------------------------------------------------------------------------------------
# 5) Excitation / evaluation
# --------------------------------------------------------------------------------------------
EXC_NODES = [6, 7, 9, 10]               # crank pins, torque shared equally
CRANK_NODE = 6                          # angle used for the order excitation (transient)
RESP_ELEMENTS = ["Segment5", "RotSD2", "Primary_Damper", "Disc_Package", "Chain", "RWD1", "Tyre_to_Ground"]
RPM_MAX = 14000.0
ORDERS = np.arange(0.5, 6.01, 0.5)      # V4 with uneven firing: half orders exist
F_MAX_PLOT = 2500.0                     # Hz, upper limit of the FRF plots


# --------------------------------------------------------------------------------------------
# 6) Transient manoeuvres (shared 1:1 by Python and Modelica)                         # EST all
#    engine torque at the crank pins: T(t) = ramp-in to T0 over t_init, step T0->T1 at t_step
#    (cosine ramp of length t_ramp). Optional order ripple sum A_k sin(k*phi_crank).
#    Load on the last node (Generic): speed-controlled dyno / road load
#        T_load = -(T0*ramp_in(t) + kp*(w_last - w0))
# --------------------------------------------------------------------------------------------
def manoeuvres():
    base = dict(rpm0=5000.0, t_init=0.2, t_step=1.0, t_ramp=0.02, t_end=3.0, kp=100.0,
                ripple={}, dt_out=2e-4, nonlinear=True)
    tipin = dict(base, name="TipIn", T0=-25.0, T1=100.0)
    tipout = dict(base, name="TipOut", T0=100.0, T1=-25.0)
    tipin_lin = dict(tipin, name="TipInLinear", nonlinear=False)
    tipin_rip = dict(tipin, name="TipInRipple", t_end=2.0,
                     ripple={1.0: 20.0, 1.5: 15.0, 2.0: 60.0, 3.0: 30.0, 4.0: 20.0})   # Nm total, in phase
    return [tipin, tipout, tipin_lin, tipin_rip]
