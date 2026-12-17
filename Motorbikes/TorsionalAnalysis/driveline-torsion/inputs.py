"""
inputs.py - all inputs of the 1D torsional driveline model.

Data source: Excel sheet "1D-Torsional System" (OneNote tab "Torsional Vibration Measurement AM63 2").
Every value marked  # EST  is an assumption and has to be replaced / confirmed.

Units: SI (kg m^2, N m/rad, N m s/rad, rad, s). The sheet values are copied in SI (first column).

REFERRED COORDINATES. The model runs everything at crankshaft speed. The sheet (sections 1-2) is already
referred. Any value measured on a component that turns at another speed is entered PHYSICALLY below and
referred with its speed ratio n = omega_component / omega_crank (section 0):
    J, k, c -> x n^2      torque T -> T n      angle phi -> phi / n      speed omega -> omega / n
Results are converted back with the same n where they are reported at the component (e.g. damper twist).
"""
import numpy as np

# --------------------------------------------------------------------------------------------
# 0) Speed ratios and referral to the crank (2026-12-16)
# --------------------------------------------------------------------------------------------
PRIMARY_RATIO = 0.48                       # clutch-basket speed / crank speed (data 2026-12-14)


def ref_k(x, n):
    """Stiffness, damping or inertia at speed ratio n -> crank-referred."""
    return x * n**2


def ref_T(T, n):
    """Torque at speed ratio n -> crank-referred."""
    return T * n


def ref_phi(phi, n):
    """Angle at speed ratio n -> crank-referred."""
    return phi / n


# Primary damper, PHYSICAL values at clutch-basket speed (data 2026-12-09 / 2026-12-15, confirmed
# 2026-12-16 as measured at the basket). Referred values follow in section 4 (PRIMARY_DAMPER).
PRIMARY_DAMPER_PHYS = dict(
    n=PRIMARY_RATIO,
    k_drive=77.0 * 180.0 / np.pi,          # Nm/rad at the damper (77 Nm/deg), drive side
    k_coast=37.0 * 180.0 / np.pi,          # Nm/rad at the damper (37 Nm/deg), coast side
    phi_stop=np.deg2rad(5.0),              # bump stop +-5 deg at the damper
    T_fric=30.0,                           # Nm friction disc torque at the damper
    phi_presl=np.deg2rad(0.05),            # pre-sliding twist of the disc at the damper          # EST
)
_PDn = PRIMARY_DAMPER_PHYS["n"]
K_PD_REF = ref_k(PRIMARY_DAMPER_PHYS["k_drive"], _PDn)          # 1016 Nm/rad crank-referred (sheet: 1110)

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
    ("Primary_Damper",      16, 17, K_PD_REF,   0.05, "S"),   # 77 Nm/deg at the basket -> 1016 Nm/rad (sheet: 1.11e3)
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
#   All values below are CRANK-REFERRED, computed from PRIMARY_DAMPER_PHYS (section 0):
#   77 / 37 Nm/deg at the basket -> 1016 / 488 Nm/rad; +-5 deg -> +-10.4 deg; 30 Nm -> 14.4 Nm.
_P = PRIMARY_DAMPER_PHYS
_phi_phys = _P["phi_stop"] * np.array([-1.0, -0.5, 0.0, 0.5, 1.0])         # table at the damper
_T_phys = np.where(_phi_phys >= 0, _P["k_drive"] * _phi_phys, _P["k_coast"] * _phi_phys)
PRIMARY_DAMPER = dict(
    element="Primary_Damper",
    ratio=_P["n"],                                   # speed ratio, for reporting at the damper
    phi_pts=ref_phi(_phi_phys, _P["n"]),             # rad, crank-referred; asymmetric bilinear spring
    T_pts=ref_T(_T_phys, _P["n"]),                   # Nm, crank-referred; drive (+) / coast (-)
    sK=1.0,                                          # scale of the whole spring characteristic
    phi_stop=ref_phi(_P["phi_stop"], _P["n"]),       # bump stop, crank-referred (+-10.4 deg)
    k_stop=1.0e5,                                    # Nm/rad crank-referred, bump stop stiffness        # EST
    T_fric=ref_T(_P["T_fric"], _P["n"]),             # Nm crank-referred (14.4 Nm)
    phi_presl=ref_phi(_P["phi_presl"], _P["n"]),     # rad crank-referred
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
RPM_MAX = 20000.0                       # analysis range 4000-20000 rpm (2026-12-09)
ORDERS = np.arange(0.5, 6.01, 0.5)      # V4 with uneven firing: half orders exist (Campbell)
F_MAX_PLOT = 2500.0                     # Hz, upper limit of the FRF plots


# --------------------------------------------------------------------------------------------
# 6) Engine and transient manoeuvres (shared 1:1 by Python and Modelica)              # EST all
#    Engine torque at the crank pins: piecewise linear table T_pts (t, Nm) for the BASELINE engine,
#        T_prog = ef * T_table(t) where T_table > 0 (drive side scaled by the engine factor ef),
#                 T_table(t)      where T_table <= 0 (coast torque unchanged)
#        + per-cylinder order excitation (see below)
#    Speed: dyno on the last node (Generic) follows the table rpm_pts:
#        T_load = J_total * dw_ref/dt - T_prog(t) - kp * (w_last - w_ref(t))
#    All nodes start with zero twist at w_ref(0).
# --------------------------------------------------------------------------------------------
ENGINE = dict(
    T_max=120.0,          # Nm at the crank, full load, baseline engine                # EST
    T_coast=-25.0,        # Nm, closed throttle / ignition cut (engine braking)        # EST
)
# Torque ripple in the transient models = the real per-cylinder excitation of crank-torsion-rootcause
# (same as the phasor analysis): every cylinder at its own crank pin, gas + oscillating-mass torque,
# order phasors tabulated over rpm and interpolated at the actual crank speed.
#   T_cyl = T_prog/4 + lf(t) * Re(sum_k G_k(rpm) e^{j k phi}) + s(t) * Re(sum_k M_k(rpm) e^{j k phi})
#   lf = max(0, T_prog)/T_max (gas part follows the load; zero during an ignition cut), s = ramp-in.
TRANSIENT_MAX_ORDER = 6.0                 # orders 0.5 .. 6 in the time domain (phasor: up to 12)
EXC_RPM_GRID = np.arange(2000.0, 21001.0, 500.0)


def manoeuvres(ef=1.0, ripple=True):
    """ef: engine torque factor (1.0 baseline, 0.9 for the -10 % engine). Coast torque is not scaled.
    Speeds (EST): tip-in / tip-out at corner exit 8000 rpm, quickshift (upshift) at 16000 rpm,
    run-up 4000 -> 20000 rpm at full load."""
    Tm, Tc = ENGINE["T_max"], ENGINE["T_coast"]
    base = dict(ef=ef, t_end=2.0, dt_out=2e-4, kp=100.0, ripple=bool(ripple), nonlinear=True,
                rpm_pts=[(0.0, 8000.0), (100.0, 8000.0)], clutch=dict(CLUTCH))
    # closed throttle (tip-in / tip-out): engine-brake control keeps the drag just below the anti-hopping
    # threshold (EST, 2026-12-15); with the ignition-cut drag of -25 Nm the slipper would slip continuously
    # and the engine would run away from the wheel speed (see notebook 05).
    Tcl = -0.9 * CLUTCH["T_cap_coast"]
    tipin = dict(base, name="TipIn", T_pts=[(0, 0), (0.2, Tcl), (1.0, Tcl), (1.02, Tm), (100, Tm)])
    tipout = dict(base, name="TipOut", t_end=1.4,
                  T_pts=[(0, 0), (0.2, Tm), (1.0, Tm), (1.02, Tcl), (100, Tcl)])
    qs = dict(base, name="Quickshift", rpm_pts=[(0.0, 16000.0), (100.0, 16000.0)],     # 40 ms ignition cut
              T_pts=[(0, 0), (0.2, Tm), (1.0, Tm), (1.005, Tc), (1.045, Tc), (1.06, Tm), (100, Tm)])
    runup = dict(base, name="RunUp", t_end=4.4, rpm_pts=[(0.0, 4000.0), (0.4, 4000.0), (4.4, 20000.0), (100, 20000.0)],
                 T_pts=[(0, 0), (0.2, Tm), (100, Tm)])
    lin = dict(tipin, name="TipInLinear", nonlinear=False, ripple=False, clutch=None)
    return [tipin, tipout, qs, runup, lin, upshift(ef=ef, ripple=ripple)]


def upshift(rpm=16000.0, t_cut=None, T_cap=None, ef=1.0, ripple=True, g_from=4, g_to=5, name="Upshift45"):
    """Upshift with a real ratio change (section 8): ignition cut, old dog out, free flight, new dog in,
    clutch slips to synchronise the crank, torque returns after t_cut."""
    Tm, Tc = ENGINE["T_max"], ENGINE["T_coast"]
    sh = dict(SHIFT, t_cut=SHIFT["t_cut"] if t_cut is None else t_cut)
    t0, tc = sh["t0"], sh["t_cut"]
    q = GEARBOX["ratios"]
    return dict(name=name, ef=ef, t_end=t0 + 0.4, dt_out=1e-4, kp=100.0, ripple=bool(ripple), nonlinear=True,
                rpm_pts=[(0.0, rpm), (100.0, rpm)],
                T_pts=[(0, 0), (0.2, Tm), (t0, Tm), (t0 + sh["dt_off"], Tc), (t0 + tc, Tc),
                       (t0 + tc + sh["dt_on"], Tm), (100, Tm)],
                clutch=dict(CLUTCH, T_cap=CLUTCH["T_cap"] if T_cap is None else T_cap),
                shift=dict(sh, q_old=q[g_from] / q[GEARBOX["ref_gear"]], q_new=q[g_to] / q[GEARBOX["ref_gear"]],
                           g_from=g_from, g_to=g_to))


# --------------------------------------------------------------------------------------------
# 8) Clutch slip and gear change (2026-12-14)
#    Ratios are speed ratios (output / input). The sheet is assumed to be referred to crank speed
#    in GEARBOX["ref_gear"] (EST); downstream of the gearbox everything stays in that referral and the
#    gearbox block applies q = ratio(gear) / ratio(ref_gear) to the speed (and 1/q to the torque).
# --------------------------------------------------------------------------------------------
# PRIMARY_RATIO: see section 0
GEARBOX = dict(
    element="RotSD3",                      # PrimaryShaft -> SecondaryShaft; its k, c become the dog contact
    ratios={4: 0.80, 5: 0.87},             # output / input speed (data 2026-12-14)
    ref_gear=4,                            # EST: gear the sheet is referred to
    dog_gap=np.radians(10.0) / (PRIMARY_RATIO * 0.80),   # EST: +-10 deg dog free play (20 deg window) at the output,
                                           #      referred to crank angle (/ overall ratio in ref gear)
)
CLUTCH = dict(
    element="Disc_Package",                # Clutch_PD (basket) -> ClutchPackage; slips at T_cap
    T_cap_clutch=370.0,                    # Nm AT THE CLUTCH, drive-side capacity (data 2026-12-15)
    T_cap=370.0 * PRIMARY_RATIO,           # = 177.6 Nm crank-referred, drive side
    T_coast_clutch=32.0,                   # Nm AT THE CLUTCH, anti-hopping threshold (data 2026-12-15)
    T_cap_coast=32.0 * PRIMARY_RATIO,      # = 15.4 Nm crank-referred, coast side (slipper opens)
    n=4.0,                                 # sharpness of the stick -> slip transition (1 = Dahl)
    w_eps=0.01,                            # rad/s, regularisation of |slip rate|
)
SHIFT = dict(
    t0=1.0,                                # ignition cut starts [s]
    dt_off=0.005,                          # torque ramp down [s]
    t_cut=0.040,                           # ignition cut duration [s]; measured shifts 0.033 .. 0.071 s
    dt_on=0.015,                           # torque ramp back [s]
    t_dis=0.005, dt_dis=0.005,             # old dog unloads/disengages: from t0 + t_dis over dt_dis   # EST
    t_eng=0.015,                           # new dog starts to engage (free flight over) at t0 + t_eng    # EST
)


# --------------------------------------------------------------------------------------------
# 7) Phasor / order analysis (run_phasor.py)
#    Excitation per cylinder (gas + oscillating mass, order spectrum, firing angles) is taken from
#    the crank-torsion-rootcause study of the same engine, so both studies share one engine model.
# --------------------------------------------------------------------------------------------
import os as _os
ROOTCAUSE_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "crank-torsion-rootcause")
FIRING = "A"                       # firing variant of crank-torsion-rootcause inputs.engine()   # EST
CYLINDER_NODES = {"A1": 6, "B1": 7, "A2": 9, "B2": 10}   # cylinder -> crank-pin node of this sheet  # EST
PHASOR_RPM = (4000.0, 20000.0, 25.0)                     # rpm min, max, step (2026-12-09)
RPM_OPERATING = (4000.0, 20000.0)                        # analysis range (2026-12-09)
PHASOR_ORDERS = np.arange(0.5, 12.01, 0.5)
PHASOR_ELEMENTS = ["Segment2", "Half_MainJournal1", "RotSD2", "Primary_Damper", "RotSD3", "Chain", "RWD1"]
