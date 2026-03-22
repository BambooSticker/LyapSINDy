import re
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.integrate import solve_ivp
from pysindy.feature_library import FourierLibrary
import pysindy as ps



def build_features_with_partials(
    X,
    basis="polynomial",
    degree=None,
    n_frequencies=None,
    poly_kwargs=None,
    fourier_kwargs=None,
    include_bias=False
):
    """Build features (polynomial, Fourier, or both) and their partial derivatives.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_vars)
        Raw input features.
    basis : {"polynomial", "poly", "fourier", "both", "poly+fourier"}
        Which basis to use. "both" concatenates polynomial and Fourier features.
    degree : int or None
        Polynomial degree (used when polynomial features are enabled).
    n_frequencies : int or None
        Number of Fourier frequencies (used when Fourier features are enabled).
    coeffs : array-like or None
        Optional linear coefficients to post-multiply theta by.
        If provided, both `theta` and `dtheta` are post-multiplied.
    poly_kwargs : dict or None
        Extra kwargs forwarded to sklearn PolynomialFeatures(...).
    fourier_kwargs : dict or None
        Extra kwargs forwarded to PySINDy FourierLibrary(...).

    Returns
    -------
    theta : (n_samples, n_features)
        Feature matrix.
    dtheta : (n_vars, n_samples, n_features)
        Partial derivatives of each feature w.r.t. each input variable.

    Notes
    -----
    - Bias is always excluded.
    - Fourier partial derivatives are parsed from feature names and assume
      the standard form sin(k*x_j) / cos(k*x_j). Unparsed features default to zero.
    """

    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D array (n_samples, n_vars); got shape {X.shape}")

    n_samples, n_vars = X.shape

    poly_kwargs = {} if poly_kwargs is None else dict(poly_kwargs)
    fourier_kwargs = {} if fourier_kwargs is None else dict(fourier_kwargs)

    basis_key = str(basis).strip().lower()

    def _poly_theta_dtheta():
        if degree is None:
            raise ValueError("Polynomial features requested but `degree` is None.")

        poly = PolynomialFeatures(int(degree), include_bias=False, **poly_kwargs)
        theta = poly.fit_transform(X)
        powers = poly.powers_  # (n_features, n_vars)

        n_features = powers.shape[0]
        dtheta = np.zeros((n_vars, n_samples, n_features), dtype=theta.dtype)

        # d/dx_k prod_j x_j^{p_j} = p_k * x_k^{p_k-1} * prod_{j!=k} x_j^{p_j}
        for k in range(n_vars):
            pk = powers[:, k]
            powers_minus = powers.copy()
            powers_minus[:, k] = np.maximum(pk - 1, 0)
            mon = np.prod(X[:, None, :] ** powers_minus[None, :, :], axis=2)
            dtheta[k] = pk[None, :] * mon

        return theta, dtheta

    def _fourier_theta_dtheta():
        if n_frequencies is None:
            raise ValueError("Fourier features requested but `n_frequencies` is None.")

        lib = FourierLibrary(n_frequencies=int(n_frequencies), **fourier_kwargs)
        theta = lib.fit_transform(X)

        # Try to get feature names for robust derivative parsing
        names = None
        for attr in ("get_feature_names", "get_feature_names_out"):
            if hasattr(lib, attr):
                try:
                    names = getattr(lib, attr)()
                    break
                except TypeError:
                    # Some versions require input feature names
                    try:
                        names = getattr(lib, attr)([f"x{i}" for i in range(n_vars)])
                        break
                    except Exception:
                        pass
                except Exception:
                    pass

        if names is None:
            names = [f"f{i}" for i in range(theta.shape[1])]

        names = [str(n) for n in names]
        n_features = theta.shape[1]
        dtheta = np.zeros((n_vars, n_samples, n_features), dtype=theta.dtype)

        patterns = [
            re.compile(r"^(sin|cos)\(([-+]?\d*\.?\d+)\s*\*?\s*x(\d+)\)$"),
            re.compile(r"^(sin|cos)\(([-+]?\d*\.?\d+)\s+?x(\d+)\)$"),
            re.compile(r"^(sin|cos)\(([-+]?\d*\.?\d+)\s*\*?\s*x_(\d+)\)$"),
            re.compile(r"^(sin|cos)\(([-+]?\d*\.?\d+)\s*\*?\s*x\[(\d+)\]\)$"),
        ]

        for j_name, name in enumerate(names):
            s = str(name).replace(" ", "")

            trig = k = var_idx = None
            for pat in patterns:
                m = pat.match(s)
                if m:
                    trig = m.group(1)
                    k = float(m.group(2))
                    var_idx = int(m.group(3))
                    break

            if trig is None or var_idx is None:
                continue
            if not (0 <= var_idx < n_vars):
                continue

            x = X[:, var_idx]
            if trig == "sin":
                dtheta[var_idx, :, j_name] = k * np.cos(k * x)
            else:  # cos
                dtheta[var_idx, :, j_name] = -k * np.sin(k * x)

        return theta, dtheta

    # Decide which bases to compute
    use_poly = basis_key in {"polynomial", "poly", "both", "poly+fourier", "polynomial+fourier"}
    use_fourier = basis_key in {"fourier", "both", "poly+fourier", "polynomial+fourier"}

    if basis_key in {"polynomial", "poly"}:
        theta, dtheta = _poly_theta_dtheta()
    elif basis_key == "fourier":
        theta, dtheta = _fourier_theta_dtheta()
    elif basis_key in {"both", "poly+fourier", "polynomial+fourier"}:
        blocks_theta = []
        blocks_dtheta = []

        # Allow enabling only one side by leaving its order None
        if use_poly and degree is not None:
            t_p, dt_p = _poly_theta_dtheta()
            blocks_theta.append(t_p)
            blocks_dtheta.append(dt_p)
        if use_fourier and n_frequencies is not None:
            t_f, dt_f = _fourier_theta_dtheta()
            blocks_theta.append(t_f)
            blocks_dtheta.append(dt_f)

        if len(blocks_theta) == 0:
            raise ValueError("basis='both' requires at least one of `degree` or `n_frequencies` to be provided.")

        theta = np.concatenate(blocks_theta, axis=1)
        dtheta = np.concatenate(blocks_dtheta, axis=2)
    else:
        raise ValueError("basis must be one of {'polynomial','poly','fourier','both','poly+fourier'}. ")

    if include_bias:
        theta = np.hstack([np.ones((n_samples, 1), dtype=theta.dtype), theta])
        dtheta = np.concatenate([np.zeros((n_vars, n_samples, 1), dtype=dtheta.dtype), dtheta], axis=2)

    return theta, dtheta


def data_generation(
    truth_ode,
    t_span=(0.0, 40.0),
    x0=np.array([1.5, -0.5]),
    dt=0.05,
    x_noise_std=0.0,
    seed=None,
):
    """
    Generate data from an ODE system with optional additive Gaussian noise.

    Parameters
    ----------
    truth_ode : callable
        Function f(t, x) returning dx/dt.
    t_span : tuple(float, float)
        Time interval (t0, tf).
    x0 : array-like, shape (n_vars,) or (n_traj, n_vars)
        Initial states. Multiple initial states can be provided as a 2D array.
    dt : float
        Time step for output sampling.
    x_noise_std : float or array-like, optional
        Standard deviation of additive Gaussian noise for each variable. Can be scalar or shape (n_vars,).
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    X : ndarray
        - If a single initial state is provided (x0 shape (n_vars,)), returns `X` and `dX` with shape `(n_steps-1, n_vars)`.
        - If multiple initial states are provided (x0 shape (n_traj, n_vars)), returns `X` and `dX` with shape `(n_traj*(n_steps-1), n_vars)` by stacking trajectories along the first axis in the same order as `x0`.
    dX : ndarray
        See above for shapes. Finite-difference estimate of derivative.
    """
    # time grid
    t0, tf = float(t_span[0]), float(t_span[1])
    if tf <= t0:
        raise ValueError(f"t_span must satisfy t_span[1] > t_span[0]; got {t_span}")
    if dt <= 0:
        raise ValueError(f"dt must be positive; got {dt}")

    n_steps = int(np.floor((tf - t0) / dt)) + 1
    t_eval = np.linspace(t0, tf, n_steps)

    # normalize x0 to shape (n_traj, n_vars)
    x0_arr = np.asarray(x0, dtype=float)
    if x0_arr.ndim == 1:
        x0_arr = x0_arr[None, :]
    elif x0_arr.ndim != 2:
        raise ValueError(f"x0 must be shape (n_vars,) or (n_traj, n_vars); got {x0_arr.shape}")

    n_traj, n_vars = x0_arr.shape

    # noise handling
    no_noise = (x_noise_std is None) or (isinstance(x_noise_std, (int, float)) and float(x_noise_std) == 0.0)
    rng = np.random.default_rng(seed)

    x_noise_std_arr = None
    if not no_noise:
        x_noise_std_arr = np.asarray(x_noise_std, dtype=float)
        if x_noise_std_arr.ndim == 0:
            x_noise_std_arr = np.full(n_vars, float(x_noise_std_arr))
        elif x_noise_std_arr.shape != (n_vars,):
            raise ValueError(
                f"x_noise_std must be scalar or shape ({n_vars},), got {x_noise_std_arr.shape}"
            )

    X_list = []
    dX_list = []

    for i in range(n_traj):
        sol = solve_ivp(
            fun=lambda t, x: truth_ode(t, x),
            t_span=(t0, tf),
            y0=x0_arr[i],
            t_eval=t_eval,
            method="RK45",
            rtol=1e-7,
            atol=1e-9,
        )

        X_true = sol.y.T  # (n_steps, n_vars)
        fd = ps.FiniteDifference(order=3)
        dX = fd._differentiate(X_true, t_eval)

        if no_noise:
            X_list.append(X_true)
            dX_list.append(dX)
        else:
            X_noisy = X_true + rng.normal(0.0, x_noise_std_arr, size=X_true.shape)
            X_list.append(X_noisy)
            dX_list.append(dX)

    # Stack trajectories into a dataset
    # - single x0: keep backward compatible 2D outputs
    # - multiple x0: vertically stack trajectories into one long 2D dataset
    if np.asarray(x0).ndim == 1:
        return X_list[0], dX_list[0]

    X_out = np.vstack(X_list)   # (n_traj*(n_steps-1), n_vars)
    dX_out = np.vstack(dX_list) # (n_traj*(n_steps-1), n_vars)

    return X_out, dX_out


def extract_coefficients(m):
    coeff_f = None
    if hasattr(m, "cf"):
        coeff_f = np.zeros((max(m.Nx) + 1, max(m.Kf) + 1))
        for i in m.Nx:
            for k in m.Kf:
                coeff_f[i, k] = m.cf[i, k].value

    coeff_v = None
    if hasattr(m, "cv"):
        coeff_v = np.zeros(max(m.Kv) + 1)
        for k in m.Kv:
            coeff_v[k] = m.cv[k].value

    return coeff_f, coeff_v



# PLOTTING FUNCTIONS

def plot_phase_portrait_V_Fnorm_and_coeff_dots(
    ode,
    Xi,
    V_fn,
    term_names=['x', 'y', '$x^2$', 'xy', '$y^2$', '$x^3$', '$x^2y$', '$xy^2$', '$y^3$'],
    eqn_names=['$\\dot{x}$', '$\\dot{y}$'],
    xlim=(-3, 3),
    ylim=(-3, 3),
    n=200,
    density=1.2,
    linewidth=1.0,
    arrowsize=1.0,
    arrowstyle='-|>',
    cmap_V="viridis",
    cmap_speed="plasma",
    cmap_coeff="RdYlBu_r",
    V_vmin=None,
    V_vmax=None,
    speed_vmin=None,
    speed_vmax=None,
    normalize=False,
    thresh=1e-6,
    size_scale=300,
    figsize=(13.0, 3.6),
    title_phase="Phase portrait",
    title_V="Lyapunov V(x)",
    title_speed="‖F(x)‖",
    title_coeff="Coefficients",
    phase_cb_fraction=0.046,
    V_cb_fraction=0.046,
    speed_cb_fraction=0.046,
    coeff_cb_fraction=0.30,
    X_traj=None,
    traj_kwargs=None,
    savepath=None,
):
    """Four-panel visualization:

    1) Phase portrait (streamplot) WITHOUT color.
    2) Heatmap of Lyapunov function value V(x).
    3) Heatmap of vector-field speed ‖F(x)‖.
    4) Coefficient dot plot for Xi.

    Subplots (2), (3), and (4) each have their own colorbar.

    Parameters
    ----------
    ode : callable
        ODE right-hand-side. Accepts either `ode(t, x)` or `ode(x)` and returns a length-2 vector.
    Xi : array-like, shape (p, d)
        Coefficient matrix (p library terms, d state equations).
    V_fn : callable
        Lyapunov function. Must accept either (x, y) scalars or arrays and return V.
        Example:
            def V_fn(x, y, coeff_v=...):
                basis = np.array([...], dtype=float)
                return basis @ coeff_v
    normalize : bool
        If True, normalize U,V directions to unit vectors before plotting the phase portrait.
        (Streamlines direction is the same; magnitude is removed from U,V.)
    X_traj : array-like, shape (n_points, 2) or None
        Optional trajectory to overlay on the phase portrait subplot.
    traj_kwargs : dict or None
        Optional kwargs forwarded to `ax_phase.plot(...)` for styling the trajectory.

    Returns
    -------
    fig, axes
        axes is a tuple: (ax_phase, ax_V, ax_speed, ax_coeff)
    """

    ticks = [-3, -2, -1, 0, 1, 2, 3]

    # Robust evaluation: allow ode(t, x) or ode(x)
    def _eval_F(fn, x):
        try:
            out = fn(0.0, x)
        except TypeError:
            out = fn(x)
        out = np.asarray(out, dtype=float).reshape(-1)
        if out.size < 2:
            raise ValueError("ode must return a vector with at least 2 entries.")
        return out[:2]

    # Robust evaluation: allow V_fn(x, y) on arrays; fallback to vectorize for scalar-only functions
    def _eval_V(V, X1, X2):
        try:
            Z = V(X1, X2)
            return np.asarray(Z, dtype=float)
        except Exception:
            V_vec = np.vectorize(lambda a, b: float(V(a, b)))
            return V_vec(X1, X2).astype(float)

    # Build grid
    x1 = np.linspace(xlim[0], xlim[1], n)
    x2 = np.linspace(ylim[0], ylim[1], n)
    X1, X2 = np.meshgrid(x1, x2)

    U = np.zeros_like(X1, dtype=float)
    Vv = np.zeros_like(X2, dtype=float)

    for i in range(X1.shape[0]):
        for j in range(X1.shape[1]):
            fx = _eval_F(ode, np.array([X1[i, j], X2[i, j]]))
            U[i, j] = float(fx[0])
            Vv[i, j] = float(fx[1])

    speed = np.hypot(U, Vv)

    if normalize:
        eps = 1e-12
        U_plot = U / (speed + eps)
        V_plot = Vv / (speed + eps)
    else:
        U_plot, V_plot = U, Vv

    # Lyapunov heatmap
    V_map = _eval_V(V_fn, X1, X2)

    # Color limits
    Vmin = float(np.nanmin(V_map)) if V_vmin is None else float(V_vmin)
    Vmax = float(np.nanmax(V_map)) if V_vmax is None else float(V_vmax)
    if Vmax <= Vmin:
        raise ValueError(f"Invalid V color limits: V_vmin={Vmin}, V_vmax={Vmax} (need V_vmax > V_vmin).")

    smin = float(np.nanmin(speed)) if speed_vmin is None else float(speed_vmin)
    smax = float(np.nanmax(speed)) if speed_vmax is None else float(speed_vmax)
    if smax <= smin:
        raise ValueError(f"Invalid speed color limits: speed_vmin={smin}, speed_vmax={smax} (need speed_vmax > speed_vmin).")

    # Prepare coefficient labels
    Xi = np.asarray(Xi)
    if Xi.ndim != 2:
        raise ValueError(f"Xi must be a 2D array; got shape {Xi.shape}")
    p, d = Xi.shape

    if term_names is None:
        term_names = [f"term {i+1}" for i in range(p)]
    if eqn_names is None:
        eqn_names = [f"$\\dot z_{j+1}$" for j in range(d)]

    if len(term_names) != p:
        raise ValueError(f"term_names must have length {p} (got {len(term_names)}).")
    if len(eqn_names) != d:
        raise ValueError(f"eqn_names must have length {d} (got {len(eqn_names)}).")

    # Figure layout: 1x4
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, 4, width_ratios=[2, 2.2, 2.2, 0.9], wspace=0.35)

    ax_phase = fig.add_subplot(gs[0, 0])
    ax_V = fig.add_subplot(gs[0, 1])
    ax_speed = fig.add_subplot(gs[0, 2])
    ax_coeff = fig.add_subplot(gs[0, 3])

    # --- (1) Phase portrait: NO color ---
    ax_phase.streamplot(
        x1,
        x2,
        U_plot,
        V_plot,
        color="k",
        density=density,
        linewidth=linewidth,
        arrowsize=arrowsize,
        arrowstyle=arrowstyle,
    )
    # Optional trajectory overlay on phase portrait
    if X_traj is not None:
        Xt = np.asarray(X_traj, dtype=float)
        if Xt.ndim != 2 or Xt.shape[1] != 2:
            raise ValueError(f"X_traj must have shape (n_points, 2); got {Xt.shape}")

        _traj_kwargs = {"linewidth": 1.5, "color": "red", "zorder": 5}
        if traj_kwargs is not None:
            _traj_kwargs.update(dict(traj_kwargs))

        ax_phase.plot(Xt[:, 0], Xt[:, 1], **_traj_kwargs)
        ax_phase.scatter([Xt[0, 0]], [Xt[0, 1]], s=60, marker="*", color=_traj_kwargs.get("color", "red"),
                         linewidths=0.8, zorder=_traj_kwargs.get("zorder", 5) + 1)
    ax_phase.set_xlim(*xlim)
    ax_phase.set_ylim(*ylim)
    ax_phase.set_aspect("equal", adjustable="box")
    ax_phase.set_xticks(ticks)
    ax_phase.set_yticks(ticks)
    ax_phase.set_xlabel("x")
    ax_phase.set_ylabel("y")
    ax_phase.set_title(title_phase)

    # --- (2) Heatmap: Lyapunov V(x) ---
    imV = ax_V.imshow(
        V_map,
        origin="lower",
        extent=[xlim[0], xlim[1], ylim[0], ylim[1]],
        cmap=cmap_V,
        vmin=Vmin,
        vmax=Vmax,
        interpolation="nearest",
        aspect="equal",
    )
    ax_V.set_xlim(*xlim)
    ax_V.set_ylim(*ylim)
    ax_V.set_xticks(ticks)
    ax_V.set_yticks(ticks)
    ax_V.set_xlabel("x")
    ax_V.set_ylabel("y")
    ax_V.set_title(title_V)
    cbarV = fig.colorbar(imV, ax=ax_V, fraction=V_cb_fraction)
    # cbarV.set_label("V(x)")

    # --- (3) Heatmap: ‖F(x)‖ ---
    imS = ax_speed.imshow(
        speed,
        origin="lower",
        extent=[xlim[0], xlim[1], ylim[0], ylim[1]],
        cmap=cmap_speed,
        vmin=smin,
        vmax=smax,
        interpolation="nearest",
        aspect="equal",
    )
    ax_speed.set_xlim(*xlim)
    ax_speed.set_ylim(*ylim)
    ax_speed.set_xticks(ticks)
    ax_speed.set_yticks(ticks)
    ax_speed.set_xlabel("x")
    ax_speed.set_ylabel("y")
    ax_speed.set_title(title_speed)
    cbarS = fig.colorbar(imS, ax=ax_speed, fraction=speed_cb_fraction)
    # cbarS.set_label("‖F(x)‖")

    # --- (4) Dot plot: coefficients ---
    mask = np.abs(Xi) > thresh
    rows, cols = np.where(mask)
    vals = Xi[rows, cols]

    mags = np.abs(vals)
    if mags.size > 0:
        sizes = size_scale * (mags / mags.max())
        vabs = float(mags.max())
    else:
        sizes = np.array([])
        vabs = 1.0

    sc = ax_coeff.scatter(
        cols,
        rows,
        c=vals,
        s=sizes,
        cmap=cmap_coeff,
        vmin=-vabs,
        vmax=vabs,
    )

    ax_coeff.invert_yaxis()
    ax_coeff.set_xlim(-0.5, d - 0.5)
    ax_coeff.set_ylim(p - 0.5, -0.5)
    ax_coeff.set_xticks(range(d))
    ax_coeff.set_yticks(range(p))
    ax_coeff.set_xticklabels(eqn_names)
    ax_coeff.set_yticklabels(term_names)
    ax_coeff.grid(True, linewidth=0.3, alpha=0.4)
    ax_coeff.set_title(title_coeff)

    cbarC = fig.colorbar(sc, ax=ax_coeff, fraction=coeff_cb_fraction)
    cbarC.set_ticks([-1, -0.5, 0, 0.5, 1.0])  
    # cbarC.set_label("Coefficient")

    fig.tight_layout()

    if savepath is not None:
        fig.savefig(savepath, bbox_inches="tight")

    plt.show()

    return fig, (ax_phase, ax_V, ax_speed, ax_coeff)


def plot_phase_portrait(
    ode,
    trajectories=None,
    xlim=(-3, 3),
    ylim=(-3, 3),
    n=200,
    figsize=(5, 4),
    title="",
    stream_density=1.2,
    stream_linewidth=1.0,
    traj_lw=1.8,
    traj_alpha=0.9,
    xlabel="x",
    ylabel="y",
    savepath=None,
):
    """
    Plot the phase portrait (streamplot) of a learned ODE, with optional
    training trajectories overlaid.

    Parameters
    ----------
    ode : callable or tuple
        Learned ODE, or a tuple/list whose first entry is the ODE.
    trajectories : list of ndarray, optional
        Training trajectories to overlay.
        Each trajectory should have shape (T, 2).
    xlim, ylim : tuple
        Plotting domain in x and y.
    n : int
        Number of grid points per dimension.
    figsize : tuple
        Figure size.
    title : str
        Plot title.
    stream_density : float or tuple
        Density argument passed to plt.streamplot.
    stream_linewidth : float
        Line width for streamlines.
    traj_lw : float
        Line width for trajectory overlays.
    traj_alpha : float
        Transparency for trajectory overlays.
    xlabel, ylabel : str
        Axis labels.
    savepath : str, optional
        If provided, save figure to this path.

    Returns
    -------
    fig, ax
    """

    def _get_ode(obj):
        if isinstance(obj, (list, tuple)) and len(obj) >= 1:
            return obj[0]
        return obj

    def _eval_F(fn, x):
        try:
            out = fn(0.0, x)
        except TypeError:
            out = fn(x)
        out = np.asarray(out, dtype=float).reshape(-1)
        if out.size < 2:
            raise ValueError("ODE must return at least 2 components")
        return out[:2]

    ode = _get_ode(ode)

    x1 = np.linspace(xlim[0], xlim[1], n)
    x2 = np.linspace(ylim[0], ylim[1], n)
    X1, X2 = np.meshgrid(x1, x2)

    U = np.zeros_like(X1, dtype=float)
    V = np.zeros_like(X2, dtype=float)

    for i in range(X1.shape[0]):
        for j in range(X1.shape[1]):
            x = np.array([X1[i, j], X2[i, j]])
            f = _eval_F(ode, x)
            U[i, j], V[i, j] = f

    fig, ax = plt.subplots(figsize=figsize)

    ax.streamplot(
        X1,
        X2,
        U,
        V,
        arrowsize=0.8,
        density=stream_density,
        linewidth=stream_linewidth,
        color='k'
    )

    if trajectories is not None:
        for traj in trajectories:
            traj = np.asarray(traj, dtype=float)
            if traj.ndim != 2 or traj.shape[1] < 2:
                raise ValueError("Each trajectory must have shape (T, 2)")
            ax.plot(
                traj[:, 0],
                traj[:, 1],
                lw=traj_lw,
                alpha=traj_alpha,
                color='r'
            )
            ax.plot(
                traj[0, 0],
                traj[0, 1],
                marker="o",
                markersize=4,
                color='r'
            )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal", adjustable="box")

    if title:
        ax.set_title(title)

    fig.tight_layout()

    if savepath is not None:
        fig.savefig(savepath, bbox_inches="tight")

    plt.show()
    return fig, ax


def plot_error_l2_heatmap(
    ode,
    gt_ode,
    xlim=(-3, 3),
    ylim=(-3, 3),
    n=200,
    cmap="magma",
    err_vmin=None,
    err_vmax=None,
    figsize=(5, 4),
    show_colorbar=True,
    title=None,
    cb_label="‖F̂(x) − F*(x)‖₂",
    savepath=None,
):
    """
    Plot the L2 error heatmap ||F_hat(x) - F*(x)||_2 for one learned ODE.

    Parameters
    ----------
    ode : callable or tuple
        Learned ODE, or a tuple/list whose first entry is the ODE.
    gt_ode : callable
        Ground-truth ODE, callable either as gt_ode(t, x) or gt_ode(x).
    xlim, ylim : tuple
        Plotting domain in x1 and x2.
    n : int
        Number of grid points per dimension.
    cmap : str
        Colormap for error heatmap.
    err_vmin, err_vmax : float, optional
        Color limits for the heatmap. If None, inferred from the data.
    figsize : tuple
        Figure size.
    show_colorbar : bool
        Whether to show the colorbar.
    title : str, optional
        Figure title.
    cb_label : str
        Colorbar label.
    savepath : str, optional
        If provided, save figure to this path.

    Returns
    -------
    fig, ax
    """

    def _get_ode(obj):
        if isinstance(obj, (list, tuple)) and len(obj) >= 1:
            return obj[0]
        return obj

    def _eval_F(fn, x):
        try:
            out = fn(0.0, x)
        except TypeError:
            out = fn(x)
        out = np.asarray(out, dtype=float).reshape(-1)
        if out.size < 2:
            raise ValueError("ODE must return at least 2 components")
        return out[:2]

    ode = _get_ode(ode)

    x1 = np.linspace(xlim[0], xlim[1], n)
    x2 = np.linspace(ylim[0], ylim[1], n)
    X1, X2 = np.meshgrid(x1, x2)

    U_gt = np.zeros_like(X1, dtype=float)
    V_gt = np.zeros_like(X2, dtype=float)
    U = np.zeros_like(X1, dtype=float)
    V = np.zeros_like(X2, dtype=float)

    for i in range(X1.shape[0]):
        for j in range(X1.shape[1]):
            x = np.array([X1[i, j], X2[i, j]])
            f_gt = _eval_F(gt_ode, x)
            f = _eval_F(ode, x)
            U_gt[i, j], V_gt[i, j] = f_gt
            U[i, j], V[i, j] = f

    err = np.hypot(U - U_gt, V - V_gt)

    if err_vmin is None:
        err_vmin = float(np.nanmin(err))
    if err_vmax is None:
        err_vmax = float(np.nanmax(err))
    if err_vmax <= err_vmin:
        raise ValueError(f"Invalid error color limits: err_vmin={err_vmin}, err_vmax={err_vmax}")

    from mpl_toolkits.axes_grid1 import make_axes_locatable
    from matplotlib import ticker

    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(
        err,
        origin="lower",
        extent=[xlim[0], xlim[1], ylim[0], ylim[1]],
        cmap=cmap,
        vmin=err_vmin,
        vmax=err_vmax,
        interpolation="nearest",
        aspect="equal",
    )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel('x')
    ax.set_ylabel('')
    ax.set_aspect("equal", adjustable="box")

    if title is not None:
        ax.set_title(title)

    if show_colorbar:
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.08)
        cbar = fig.colorbar(im, cax=cax)
        cbar.formatter.set_powerlimits((0, 0))

        cbar.set_label(cb_label)

        
    fig.tight_layout()

    if savepath is not None:
        fig.savefig(savepath, bbox_inches="tight")

    plt.show()
    return fig, ax


def plot_error_l2_heatmap_noise_method_grid(
    ode_systems,
    gt_ode,
    noise_names=None,
    method_names=None,
    xlim=(-3, 3),
    ylim=(-3, 3),
    n=200,
    cmap="magma",
    err_vmin=None,
    err_vmax=None,
    figsize=None,
    show_colorbars=True,
    title=None,
    cb_label="",
    savepath=None,
):
    """
    Plot L2 error heatmaps ||F_hat(x) - F*(x)||_2 in a grid:
        rows    = noise levels
        columns = methods

    Parameters
    ----------
    ode_systems : list of lists
        Nested list of learned models.
        ode_systems[i][j] is the j-th method under the i-th noise level.

        Each entry can be either:
            - an ODE callable
            - a tuple/list whose first element is the ODE, e.g. (ode, Xi)

    gt_ode : callable
        Ground-truth ODE, callable either as gt_ode(t, x) or gt_ode(x).

    noise_names : list of str, optional
        Labels for each noise level (row labels).

    method_names : list of str, optional
        Labels for each method (column titles).

    xlim, ylim : tuple
        Plotting domain.

    n : int
        Number of grid points per dimension.

    cmap : str
        Colormap for error heatmaps.

    err_vmin, err_vmax : float, optional
        Shared color limits across all subplots.
        If None, inferred from all heatmaps.

    figsize : tuple, optional
        Figure size.

    show_colorbars : bool
        Whether to show a colorbar for each subplot.

    title : str, optional
        Figure supertitle.

    cb_label : str
        Colorbar label.

    savepath : str, optional
        Path to save the figure.

    Returns
    -------
    fig, axes
    """
    import numpy as np
    import matplotlib.pyplot as plt

    if not isinstance(ode_systems, (list, tuple)) or len(ode_systems) == 0:
        raise ValueError("ode_systems must be a non-empty nested list or tuple")

    n_noise = len(ode_systems)

    if not all(isinstance(row, (list, tuple)) and len(row) > 0 for row in ode_systems):
        raise ValueError("Each entry of ode_systems must be a non-empty list or tuple")

    n_methods = len(ode_systems[0])
    if not all(len(row) == n_methods for row in ode_systems):
        raise ValueError("All rows of ode_systems must have the same number of methods")

    if noise_names is None:
        noise_names = [f"Noise {i+1}" for i in range(n_noise)]
    if method_names is None:
        method_names = [f"Method {j+1}" for j in range(n_methods)]

    if len(noise_names) != n_noise:
        raise ValueError("noise_names must have the same length as the number of noise levels")
    if len(method_names) != n_methods:
        raise ValueError("method_names must have the same length as the number of methods")

    def _get_ode(model):
        if isinstance(model, (list, tuple)) and len(model) >= 1 and not callable(model):
            return model[0]
        return model

    def _eval_F(fn, x):
        try:
            out = fn(0.0, x)
        except TypeError:
            out = fn(x)
        out = np.asarray(out, dtype=float).reshape(-1)
        if out.size < 2:
            raise ValueError("ODE must return at least 2 components")
        return out[:2]

    # Grid
    x1 = np.linspace(xlim[0], xlim[1], n)
    x2 = np.linspace(ylim[0], ylim[1], n)
    X1, X2 = np.meshgrid(x1, x2)

    # Ground-truth field
    U_gt = np.zeros_like(X1, dtype=float)
    V_gt = np.zeros_like(X2, dtype=float)
    for i in range(X1.shape[0]):
        for j in range(X1.shape[1]):
            fx = _eval_F(gt_ode, np.array([X1[i, j], X2[i, j]]))
            U_gt[i, j] = fx[0]
            V_gt[i, j] = fx[1]

    # Compute all error heatmaps
    err_grid = []
    all_errs = []

    for i in range(n_noise):
        err_row = []
        for j in range(n_methods):
            ode = _get_ode(ode_systems[i][j])

            U = np.zeros_like(X1, dtype=float)
            V = np.zeros_like(X2, dtype=float)

            for a in range(X1.shape[0]):
                for b in range(X1.shape[1]):
                    fx = _eval_F(ode, np.array([X1[a, b], X2[a, b]]))
                    U[a, b] = fx[0]
                    V[a, b] = fx[1]

            err = np.hypot(U - U_gt, V - V_gt)
            err_row.append(err)
            all_errs.append(err)
        err_grid.append(err_row)

    # Shared color limits
    emin = min(float(np.nanmin(e)) for e in all_errs) if err_vmin is None else float(err_vmin)
    emax = max(float(np.nanmax(e)) for e in all_errs) if err_vmax is None else float(err_vmax)
    if emax <= emin:
        raise ValueError(f"Invalid error color limits: err_vmin={emin}, err_vmax={emax}")

    if figsize is None:
        figsize = (4.0 * n_methods, 3.8 * n_noise)

    fig, axes = plt.subplots(n_noise, n_methods, figsize=figsize, squeeze=False)

    ticks = [-2, -1, 0, 1, 2]

    for i in range(n_noise):
        for j in range(n_methods):
            ax = axes[i, j]
            err = err_grid[i][j]

            im = ax.imshow(
                err,
                origin="lower",
                extent=[xlim[0], xlim[1], ylim[0], ylim[1]],
                cmap=cmap,
                interpolation="nearest",
                aspect="equal",
            )

            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)

            if i == 0:
                ax.set_title(method_names[j])

            if j == 0:
                ax.set_ylabel(noise_names[i])

            if show_colorbars:
                from mpl_toolkits.axes_grid1 import make_axes_locatable
                divider = make_axes_locatable(ax)
                cax = divider.append_axes("right", size="5%", pad=0.08)
                cbar = fig.colorbar(im, cax=cax, ax=ax)
                cbar.formatter.set_powerlimits((0, 0))
                cbar.set_label(cb_label)

    if title is not None:
        fig.suptitle(title)

    fig.tight_layout()

    if savepath is not None:
        fig.savefig(savepath, bbox_inches="tight")

    plt.show()
    return fig, axes


def plot_coefficient_error_vs_noise(
    coeff_list,
    coeff_truth,
    noise_levels,
    ode_labels,
    figsize=(5, 2.2),
    xlabel="Noise level",
    ylabel="Coefficient error",
    savepath="figures/coeff_error.pdf",
    show=True,
):
    """
    Plot normalized coefficient error versus noise level for multiple methods.

    Parameters
    ----------
    coeff_list : list of lists
        Nested list of learned coefficient matrices.
        coeff_list[n][m] is the coefficient matrix for the m-th method
        under the n-th noise level.
    coeff_truth : np.ndarray
        Ground-truth coefficient matrix. This function compares each
        learned coefficient matrix to coeff_truth.T, matching your
        original code.
    noise_levels : array-like
        Noise levels for the x-axis.
    ode_labels : list of str
        Labels for each method.
    figsize : tuple, optional
        Figure size.
    xlabel : str, optional
        X-axis label.
    ylabel : str, optional
        Y-axis label.
    savepath : str or None, optional
        Path to save the figure. If None, the figure is not saved.
    show : bool, optional
        Whether to display the figure.

    Returns
    -------
    fig, ax, coeff_errors
        Matplotlib figure, axis, and computed coefficient error array.
    """
    norm = np.linalg.norm
    noise_levels = np.asarray(noise_levels)

    coeff_errors = np.array([
        [
            norm(coeff_truth.T - coeff_list[n][m]) / norm(coeff_truth.T)
            for m in range(len(coeff_list[0]))
        ]
        for n in range(len(coeff_list))
    ])

    fig, ax = plt.subplots(figsize=figsize)

    n_noise, n_methods = coeff_errors.shape

    linestyles = ['-', '--', '-.', ':', '-', '--']
    markers = ['o', 's', '^', 'D', 'v', 'P']

    for j in range(n_methods):
        ax.plot(
            noise_levels,
            coeff_errors[:, j],
            linewidth=1.2,
            linestyle=linestyles[j % len(linestyles)],
            marker=markers[j % len(markers)],
            markersize=4,
            markeredgewidth=0.8,
            label=ode_labels[j],
            color='k'
        )

    ax.set_yscale('log')
    ax.set_xticks(noise_levels)
    ax.set_xticklabels([f'{x:.2f}' for x in noise_levels])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    ax.grid(True, which='major', linestyle='--', linewidth=0.5, alpha=0.4)

    ax.tick_params(axis='both', which='major', direction='in', length=4, width=0.8)
    ax.tick_params(axis='both', which='minor', direction='in', length=2, width=0.6)

    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    ax.legend(
        fontsize=9,
        ncol=1,
        handlelength=2.0,
        handletextpad=0.4,
        borderaxespad=0.2
    )

    fig.tight_layout()

    if savepath is not None:
        plt.savefig(savepath, bbox_inches='tight')

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, ax, coeff_errors