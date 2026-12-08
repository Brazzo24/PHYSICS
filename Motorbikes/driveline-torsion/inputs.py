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
#    The sheet values are ALREADY REDUCED to the crank (confirmed) -> n = 1 everywhere.
#    For physical per-shaft values one would fill in the ratios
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
# 4) Nonlinear characteristics (transient only; modal uses the linear k of ELEMENTS)
#    RWD1: free play +-lash, then linear k, then an end stop (stiffness k_stop) beyond +-phi_stop.
#    Deflection referred to the crank (same coordinates as the model).                # EST all
# --------------------------------------------------------------------------------------------
NONLINEAR = {
    "RWD1": dict(lash=np.deg2rad(1.0), phi_stop=np.deg2rad(12.0), k_stop=20 * 7.73e2),
}

# Primary damper (transient only):                                                   # EST all
#   T = sK * T_spring(delta)                       progressive spring, table, linear extrapolation
#     + k_stop * (max(0, delta-phi_stop) + min(0, delta+phi_stop))     bump stop
#     + c * d(delta)/dt                            viscous (c of ELEMENTS, i.e. the "springs etc.")
#     + T_f                                        friction disc, Dahl model:
#       dT_f/dt = (T_fric * ddelta - |ddelta| * T_f) / phi_presl    -> |T_f| <= T_fric (preload)
#       (|ddelta| regularised as sqrt(ddelta^2 + w_eps^2) for the solvers)
#   sK = 1 -> stage 1 rate = sheet value 1.11e3 Nm/rad.  Design variables: sK, T_fric.
_k1 = 1.11e3
_d1, _d2 = 4.0, 8.0                                  # deg: end of stage 1, end of the spring table
PRIMARY_DAMPER = dict(
    element="Primary_Damper",
    phi_pts=np.deg2rad([-_d2, -_d1, 0.0, _d1, _d2]),   # rad   (symmetric; may be made asymmetric)
    T_pts=np.array([-(_k1 * np.deg2rad(_d1) + 2 * _k1 * np.deg2rad(_d2 - _d1)), -_k1 * np.deg2rad(_d1), 0.0,
                    _k1 * np.deg2rad(_d1), _k1 * np.deg2rad(_d1) + 2 * _k1 * np.deg2rad(_d2 - _d1)]),  # stage 2 = 2*k1
    sK=1.0,                                          # scale of the whole spring characteristic
    phi_stop=np.deg2rad(8.0),                        # bump stop (placeholder; to be confirmed)
    k_stop=1.0e5,                                    # Nm/rad, bump stop stiffness
    T_fric=10.0,                                     # Nm, friction disc torque (preload * mu * r)
    phi_presl=np.deg2rad(0.05),                      # rad, pre-sliding twist of the friction disc
    w_eps=0.01,                                      # rad/s, regularisation of |ddelta|
)

# Transient runs use a reduced chain: nodes with J < TRANSIENT_J_MIN are merged into their
# neighbours (springs in series). This removes the 17-108 kHz local modes of End_Segment1,
# Segment3-MainJournal1, MainJournal3-Segment4 and Segment5_End (which otherwise force us-steps)
# and changes the modes below 5.7 kHz by < 0.1 %. Set 0 to run the full chain.
TRANSIENT_J_MIN = 6e-5

# --------------------------------------------------------------------------------------------
# 5) Excitation / evaluation
# --------------------------------------------------------------------------------------------
EXC_NODES = [6, 7, 9, 10]               # crank pins, torque shared equally
CRANK_NODE = 6                          # angle used for the order excitation (transient)
RESP_ELEMENTS = ["Segment5", "RotSD2", "Primary_Damper", "Disc_Package", "Chain", "RWD1", "Tyre_to_Ground"]
RPM_MAX = 21000.0                       # rev range of the same engine (crank-torsion-rootcause, EST)
ORDERS = np.arange(0.5, 6.01, 0.5)      # V4 with uneven firing: half orders exist (Campbell)
F_MAX_PLOT = 2500.0                     # Hz, upper limit of the FRF plots


# --------------------------------------------------------------------------------------------
# 6) Engine and transient manoeuvres (shared 1:1 by Python and Modelica)              # EST all
#    Engine torque at the crank pins: piecewise linear table T_pts (t, Nm) for the BASELINE engine,
#        T_prog = ef * T_table(t) where T_table > 0 (drive side scaled by the engine factor ef),
#                 T_table(t)      where T_table <= 0 (coast torque unchanged)
#        + order ripple  sum A_k sin(k*phi_crank) * max(0, T_prog(t)) / ENGINE["T_max"]   (ripple ~ load)
#    Speed: dyno on the last node (Generic) follows the table rpm_pts:
#        T_load = J_total * dw_ref/dt - T_prog(t) - kp * (w_last - w_ref(t))
#    All nodes start with zero twist at w_ref(0).
# --------------------------------------------------------------------------------------------
ENGINE = dict(
    T_max=120.0,          # Nm at the crank, full load, baseline engine                # EST
    T_coast=-25.0,        # Nm, closed throttle / ignition cut (engine braking)        # EST
    ripple={0.5: 10.0, 1.0: 20.0, 1.5: 15.0, 2.0: 60.0, 3.0: 30.0, 4.0: 20.0},   # Nm at T_max, in phase  # EST
)


def manoeuvres(ef=1.0, ripple=True):
    """ef: engine torque factor (1.0 baseline, 0.9 for the -10 % engine). Coast torque is not scaled."""
    Tm, Tc = ENGINE["T_max"], ENGINE["T_coast"]
    rip = dict(ENGINE["ripple"]) if ripple else {}
    base = dict(ef=ef, t_end=2.0, dt_out=2e-4, kp=100.0, ripple=rip, nonlinear=True,
                rpm_pts=[(0.0, 5000.0), (100.0, 5000.0)])
    tipin = dict(base, name="TipIn", T_pts=[(0, 0), (0.2, Tc), (1.0, Tc), (1.02, Tm), (100, Tm)])
    tipout = dict(base, name="TipOut", T_pts=[(0, 0), (0.2, Tm), (1.0, Tm), (1.02, Tc), (100, Tc)])
    qs = dict(base, name="Quickshift", rpm_pts=[(0.0, 9000.0), (100.0, 9000.0)],      # 40 ms ignition cut
              T_pts=[(0, 0), (0.2, Tm), (1.0, Tm), (1.005, Tc), (1.045, Tc), (1.06, Tm), (100, Tm)])
    runup = dict(base, name="RunUp", t_end=4.4, rpm_pts=[(0.0, 3000.0), (0.4, 3000.0), (4.4, 13000.0), (100, 13000.0)],
                 T_pts=[(0, 0), (0.2, Tm), (100, Tm)])
    lin = dict(tipin, name="TipInLinear", nonlinear=False, ripple={})
    return [tipin, tipout, qs, runup, lin]


# --------------------------------------------------------------------------------------------
# 7) Phasor / order analysis (run_phasor.py)
#    Excitation per cylinder (gas + oscillating mass, order spectrum, firing angles) is taken from
#    the crank-torsion-rootcause study of the same engine, so both studies share one engine model.
# --------------------------------------------------------------------------------------------
import os as _os
ROOTCAUSE_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "crank-torsion-rootcause")
FIRING = "A"                       # firing variant of crank-torsion-rootcause inputs.engine()   # EST
CYLINDER_NODES = {"A1": 6, "B1": 7, "A2": 9, "B2": 10}   # cylinder -> crank-pin node of this sheet  # EST
PHASOR_RPM = (3000.0, 21000.0, 25.0)                     # rpm min, max, step
RPM_OPERATING = (8000.0, 20000.0)                        # EST (crank-torsion-rootcause)
PHASOR_ORDERS = np.arange(0.5, 12.01, 0.5)
PHASOR_ELEMENTS = ["Segment2", "Half_MainJournal1", "RotSD2", "Primary_Damper", "RotSD3", "Chain", "RWD1"]
