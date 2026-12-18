"""All experiment parameters (module-level constants).

Each entry states its meaning, unit and source.  Where the paper gives no value ("not specified in the paper") the
value is a free design choice of the numerical study.  ``*_PAPER`` / ``*_RUN`` pairs hold the paper-scale value and the
value executed by default; every experiment's ``--full`` flag selects the ``*_PAPER`` values.
"""

# ----- Common -----
SEED = 20261218  # random seed of all simulations; not specified in the paper
S0 = 100.0  # initial stock price; not specified in the paper
T_MATURITY = 1.0  # maturity of the scaling-limit experiments, fixed independently of n (Section 3.1)
RESULTS_DIR = "results"  # output directory for tables and figures
TOL_IDENTITY = 1e-9  # acceptance tolerance for the algebraic identities (2.3), (2.5), (2.7); not specified in the paper

# ----- exp_1: discrete Polya-urn tree (Section 2.1-2.3) -----
EXP1_DEPTH = 50  # tree depth T (number of trading dates); not specified in the paper
EXP1_R0_W0 = (0, 0)  # initial urn state (R_0, W_0) (Section 2.1)
EXP1_BETA_Q = (2.0, 2.0)  # mu_q = Beta(a, b) for the likelihood-ratio-ordered pair; not specified in the paper
EXP1_BETA_ALPHA = (4.0, 2.0)  # mu_alpha = Beta(a, b), dominates mu_q in likelihood-ratio order (Remark 2.11)
EXP1_BETA_CASES = ((1.0, 1.0), (2.0, 2.0), (3.0, 1.0))  # Beta(a, b) laws for the classical urn check (Section 2.1)
EXP1_TWO_POINT_ATOMS = (0.4, 0.6)  # atoms xi_1 < xi_2 of the two-point mixtures; not specified in the paper
EXP1_TWO_POINT_W_Q = (0.5, 0.5)  # weights of mu_q on the two atoms
EXP1_TWO_POINT_W_ALPHA = (0.3, 0.7)  # weights of mu_alpha; w'_i / w_i non-decreasing (Remark 2.11)
EXP1_PATH_DEPTH = 18  # depth for explicit enumeration of all 2^T paths; not specified in the paper

# ----- exp_2: European option pricing (Theorems 2.6, 2.9) -----
EXP2_MATURITIES = (10, 20, 50)  # maturities T in trading dates
EXP2_STRIKES = (80.0, 90.0, 100.0, 110.0, 120.0)  # call strikes K
EXP2_INITIAL_STATES = ((0, 0), (3, 1))  # (R_0, W_0): prior vs posterior measure (Theorem 2.6)
EXP2_MC_PATHS_PAPER = 1_000_000  # Monte Carlo draws of the latent variable x; not specified in the paper
EXP2_MC_PATHS_RUN = 1_000_000  # executed draws
EXP2_PATH_CHECK_DEPTH = 12  # depth for the exhaustive path-probability identity (2.35)
EXP2_DISCRETE_Q = ((0.4, 0.6), (0.5, 0.5))  # two-point mu_q: atoms, weights; not specified in the paper
EXP2_DISCRETE_ALPHA_WEIGHTS = (0.3, 0.7)  # weights of mu_alpha on the same atoms

# ----- exp_3: path-dependent claims and implied trees (Section 2.4) -----
EXP3_ENUM_DEPTHS = (6, 10, 14, 18, 20)  # T <= 20 for brute-force enumeration of 2^T paths
EXP3_BARRIERS = (2, 5, 10)  # lattice barrier levels b on R_t - W_t (Example 2.13)
EXP3_REPRICE_DEPTH = 20  # depth of the repricing-speed comparison
EXP3_REPRICE_PAIRS = 200  # number of (mu_q, mu_alpha) pairs repriced; not specified in the paper
EXP3_REPRICE_BRUTE_PAIRS = 5  # pairs repriced by full path enumeration for the timing comparison; not specified in the paper
EXP3_IMPLIED_N = 20  # maturity N of the implied-tree recovery (N <= 30 for conditioning)
EXP3_GRID_CELLS = 200  # number of grid cells discretising [0, 1] for the moment problem; not specified in the paper
EXP3_FEASIBILITY_TOL = 1e-8  # max |sum_j w_j B_kj - p_k| below which the moment problem is deemed feasible

# ----- exp_4: scaling limit I (Sections 3.1, 3.2, 3.4) -----
EXP4_N_VALUES = (25, 50, 100, 200, 400, 800)  # numbers of steps n
EXP4_STRIKES = tuple(float(k) for k in range(80, 121, 5))  # strike grid K in [80, 120]
EXP4_KAPPAS = (0.5, 1.0, 2.0)  # Beta family kappa (Proposition 3.13)
EXP4_DELTAS = (0.5, 1.0)  # Beta family delta (Proposition 3.13)
EXP4_MIX_THETA = (-0.5, 0.0, 0.5)  # drift atoms theta_i of the finite mixture (Section 3.4.2)
EXP4_MIX_W_Q = (0.2, 0.5, 0.3)  # weights w_i of nu_q
EXP4_MIX_RATIO = (0.5, 1.0, 1.67)  # w'_i / w_i (unnormalised, non-decreasing); not specified in the paper
EXP4_TAK_THETA = (0.25, 0.5, 1.0)  # theta'_i > 0 of the Takaoka family (Section 3.4.3); not specified in the paper
EXP4_TAK_W = (0.3, 0.4, 0.3)  # weights w'_i of nu_alpha in the Takaoka family; not specified in the paper
EXP4_PROP33_T0 = 0.2  # t_0 > 0 of Proposition 3.3
EXP4_PROP33_M = 2.0  # M of the compact set K_n(t_0, M) of Proposition 3.3
EXP4_BS_THETA0 = 0.3  # theta_0 of the Black-Scholes special case nu_q = delta_{theta_0}
EXP4_BS_SIGMA = 0.4  # sigma of the Black-Scholes special case nu_alpha = delta_{theta_0 + sigma}

# ----- exp_5: continuous-time local volatility model (Section 3.3) -----
EXP5_V = 0.5  # prior variance v of nu_q = N(0, v), nu_alpha = N(m, v)
EXP5_M = 1.0  # mean m of nu_alpha
EXP5_PHYS_MEAN = 0.5  # mean m_P of the physical prior nu_P = N(m_P, v_P); not specified in the paper
EXP5_PHYS_VAR = 0.3  # variance v_P of nu_P; not specified in the paper
EXP5_MIX_THETA = (-1.0, 0.0, 1.0)  # point-mass prior atoms for the state-dependent volatility case
EXP5_MIX_W_Q = (0.25, 0.5, 0.25)  # weights of nu_q
EXP5_MIX_RATIO = (0.4, 1.0, 1.6)  # unnormalised w'_i / w_i, non-decreasing (likelihood-ratio order)
EXP5_TAK_ALPHA = (0.5, 1.0)  # mean and variance of nu_alpha in the Takaoka contrast case nu_q = delta_0
EXP5_PATHS_PAPER = 100_000  # simulated paths; not specified in the paper
EXP5_PATHS_RUN = 100_000
EXP5_STEPS_PAPER = 500  # time steps per path; not specified in the paper
EXP5_STEPS_RUN = 500
EXP5_LEARNING_HORIZON = 50.0  # horizon of the learning convergence test S_t -> S_0 g(theta); not specified in the paper
EXP5_LEARNING_STEPS = 2000  # time steps of the long-horizon simulation
EXP5_LOCVOL_PATHS_PAPER = 100_000  # paths of the local-volatility repricing
EXP5_LOCVOL_PATHS_RUN = 100_000
EXP5_LOCVOL_STEPS = 500  # time steps of the local-volatility repricing
EXP5_CHUNK = 20_000  # paths simulated per chunk (memory control)

# ----- exp_6: implied volatility (Section 3.5) -----
EXP6_T_SMILE = 1.0  # maturity of the smile experiment
EXP6_S0 = 1.0  # initial price in the smile experiment (Proposition 3.16)
EXP6_LEVELS = (2, 3, 4, 5, 6)  # dyadic levels m of the smile approximation
EXP6_STRIKES = tuple(0.3 + 0.05 * i for i in range(0, 37))  # strike grid for the sup-norm error
EXP6_LOGNORMAL_SIGMA = 0.3  # log-vol of the lognormal target law rho (mean one); not specified in the paper
EXP6_TWO_POINT_TARGET = ((0.8, 1.8), (0.8, 0.2))  # two-point target law: values, probabilities (mean = 1)
EXP6_SKEW_WEIGHTS = (0.85, 0.15)  # weights of the left-skewed lognormal-mixture target law
EXP6_SKEW_MEANS = (1.06, 0.66)  # component means of the skewed target; 0.85*1.06 + 0.15*0.66 = 1 (mean one)
EXP6_SKEW_VOLS = (0.2, 0.5)  # component log-volatilities of the skewed target
EXP6_D_START = 0.5  # initial spacing D of the atoms, doubled until E|Lambda - L_m| <= 2^-m
EXP6_D_MAX = 1e4  # upper cap of D
EXP6_D_MC_DRAWS = 20_000  # Monte Carlo draws (Z, J) used to estimate E|Lambda(T, X_T) - L_m| when selecting D_m; not specified in the paper
EXP6_SMILE_STRIKE_IV = (0.8, 0.9, 1.0, 1.1, 1.2)  # strikes at which implied smiles are tabulated (S_0 = 1); not specified in the paper
EXP6_ATM_MATURITIES = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)  # maturities of the ATM-decay test
EXP6_GAUSS_V = 0.5  # v of the Gaussian pair nu_q = N(0, v), nu_alpha = N(m, v)
EXP6_GAUSS_M = 1.0  # m of the Gaussian pair
EXP6_FINITE_THETA = (-1.0, 0.0, 1.0)  # atoms of the finite-support pair
EXP6_FINITE_W = (0.25, 0.5, 0.25)  # weights of nu_q
EXP6_FINITE_RATIO = (0.4, 1.0, 1.6)  # unnormalised w'_i / w_i
EXP6_MIXTURE_SMILE_THETA = (-1.0, 0.0, 1.0)  # atoms of the smile-generating mixture prior pair
EXP6_MIXTURE_SMILE_W = (0.3, 0.4, 0.3)
EXP6_MIXTURE_SMILE_RATIO = (0.3, 1.0, 1.7)

# ----- exp_7: functional convergence (Section 3.6) -----
EXP7_N_VALUES = (50, 100, 200, 400, 800)  # numbers of steps n
EXP7_PATHS_PAPER = 400_000  # Monte Carlo paths per estimate in the --full run; not specified in the paper
EXP7_PATHS_RUN = 100_000  # Monte Carlo paths per estimate in the default run; not specified in the paper
EXP7_REF_STEPS = 2000  # time steps of the continuous reference simulation
EXP7_STRIKE = 100.0  # strike K of the Asian and barrier calls
EXP7_LATTICE_BARRIERS = (0.1, 0.2, 1.0, 2.0)  # beta values (0.1, 0.2 and the wider 1.0, 2.0; not specified in the paper) on the scaled lattice variable X (barrier b_n = ceil(beta / h_n))
EXP7_STOCK_BARRIERS = (110.0, 120.0)  # constant stock barriers B > S_0
EXP7_KAPPA = 1.0  # kappa of the Beta-family tree
EXP7_DELTA = 1.0  # delta of the Beta-family tree
EXP7_MIX_THETA = (-0.5, 0.0, 0.5)  # atoms of the finite-mixture pair
EXP7_MIX_W_Q = (0.2, 0.5, 0.3)  # weights of nu_q
EXP7_MIX_RATIO = (0.5, 1.0, 1.67)  # unnormalised w'_i / w_i
EXP7_ATOM_EPS = (0.05, 0.02, 0.01, 0.005)  # relative widths of the window below B for the no-atom check
EXP7_CHUNK = 20_000  # paths simulated per chunk (memory control)
EXP7_ALIGNED_B = (10, 14, 20, 28, 40)  # integer barrier indices b with n = T b^2 / beta^2, so that beta / h_n = b exactly (no rounding)
