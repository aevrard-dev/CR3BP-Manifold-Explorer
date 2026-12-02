import src.physics as phy
from src.data import PoincareSection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from src.manifold import ManifoldResult, ManifoldBranch
import matplotlib.pyplot as plt
import numpy as np


def plot_numerical_convergence(results):
    data = np.array(results)

    # Sort data by tolerance ascending to ensure proper curve fitting and plotting
    data = data[data[:, 0].argsort()]

    tolerances = data[:, 0]
    sigmas = data[:, 2]

    # --- plotting ---
    plt.figure(figsize=(8, 6))

    # --- log-log regression ---
    log_tol = np.log10(tolerances)
    log_sigma = np.log10(sigmas)

    plt.loglog(
        tolerances,
        sigmas,
        'o',
        label='Measured'
    )

    # Dynamically find the turning point (the local minimum / optimal sweet spot)
    # where both preceding and succeeding points have higher error values.
    turning_idx = np.argmin(sigmas)

    # Split the data around the dynamic turning point for dual-regime fitting
    slope_1, intercept_1 = np.polyfit(log_tol[:turning_idx + 1], log_sigma[:turning_idx + 1], 1)
    slope_2, intercept_2 = np.polyfit(log_tol[turning_idx:], log_sigma[turning_idx:], 1)

    # fitted curves
    fit_1 = 10 ** intercept_1 * tolerances ** slope_1
    fit_2 = 10 ** intercept_2 * tolerances ** slope_2

    plt.loglog(
        tolerances,
        fit_1,
        '--',
        label=f'Fit: σ ~ tol^{slope_1:.2f}'
    )
    plt.loglog(
        tolerances,
        fit_2,
        '--',
        label=f'Fit: σ ~ tol^{slope_2:.2f}'
    )
    print(f"Dynamic turning point index: {turning_idx} (Tolerance: {tolerances[turning_idx]:.1e})")
    print(f"Power law exponent round-off regime = {slope_1:.6f}")
    print(f"Power law exponent truncation regime = {slope_2:.6f}")

    plt.xlabel('Integrator tolerance')
    plt.ylabel('Standard deviation')
    plt.title("Jacobi drift vs tolerance using adaptive DOP45")
    plt.grid(True, which='both')
    plt.legend()
    plt.show()


def plot_projection(manifold_results: list[ManifoldResult]) -> None:
    fig, ax1 = plt.subplots()

    for result in manifold_results:
        if not result.completed:
            continue

        section = result.config.poincare_map.section
        branch = result.config.branch
        label = result.label

        color = 'red' if branch is ManifoldBranch.UNSTABLE else 'green'

        raw_projection = result.get_projection()
        raw_labeled = False

        for identification, state in raw_projection:
            if section in (PoincareSection.U1, PoincareSection.U4):
                x, y = state[0], state[2]
            elif section in (PoincareSection.U2, PoincareSection.U3):
                x, y = state[1], state[3]
            else:
                raise RuntimeError(f'Wrong section')

            ax1.scatter(x, y, color=color, label=label if not raw_labeled else "", s=15)
            raw_labeled = True

        ax1.set_title(f"Phase space projection onto {section.value}")
        if section in (PoincareSection.U1, PoincareSection.U4):
            ax1.set_xlabel("x [nondimensionnalized]")
            ax1.set_ylabel("vx [nondimensionnalized]")
        else:
            ax1.set_xlabel("y [nondimensionnalized]")
            ax1.set_ylabel("vy [nondimensionnalized]")

        ax1.legend()
        ax1.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()


def draw_plot(manifolds_config_list, intersections=None, section=''):
    # ----------------------------
    # FIRST FIGURE
    # ----------------------------

    fig, ax = plt.subplots()

    legend_handles = []

    trajectory = manifolds_config_list[0].trajectories[0].strand
    # print(trajectory)
    mu = manifolds_config_list[0].config.system.mu
    primary_label = manifolds_config_list[0].config.system.primary.name
    secondary_label = manifolds_config_list[0].config.system.secondary.name
    x_lim = manifolds_config_list[0].config.system.nvz_limit_x(trajectory[0][:4], 1e-5)
    y_lim = manifolds_config_list[0].config.system.nvz_limit_y(trajectory[0][:4], 1e-5)

    E = phy.pot_eff(trajectory[0][0], trajectory[0][1], mu) + 0.5 * (trajectory[0][2] ** 2 + trajectory[0][3] ** 2)

    xmin = -1.5
    xmax = 1.2
    xlim = (-1.5, 1.5)
    ylim = (-1.5, 1.5)
    res = 5000
    # ----------------------------
    # Grid
    # ----------------------------
    x = np.linspace(xmin, xmax, res)
    y = np.linspace(*ylim, res)
    X, Y = np.meshgrid(x, y)

    Z = phy.pot_eff(X, Y, mu) - E
    allowed = Z >= 0
    ax.contourf(
        X, Y,
        allowed.astype(float),
        levels=[0, 0.5, 1],
        colors=["white", "lightgray"],
        alpha=1.0
    )

    ax.contour(
        X, Y,
        Z,
        levels=[0],
        colors='black',
        linewidths=1.5,
        alpha=0.7,
        zorder=10
    )

    for manifold in manifolds_config_list:
        if not manifold.completed:
            continue
        color = 'green' if manifold.config.branch is ManifoldBranch.STABLE else 'red'

        for i, traj in enumerate(manifold.completed):

            x, y = traj.strand.T[:2]

            line, = ax.plot(
                x,
                y,
                color=color
            )

            # store actual matplotlib color
            if i == 0:
                color = line.get_color()

        handle = Line2D(
            [0],
            [0],
            color=color,
            lw=2,
            label=manifold.label
        )

        legend_handles.append(handle)

    # initial orbit
    for manifold in manifolds_config_list:
        init_orbit = manifold.config.periodic_orbit.trajectory
        x, y = init_orbit.T[:2]
        ax.plot(x, y, linestyle='--', linewidth=2.5, color='black')

    init_handle = Line2D(
        [0],
        [0],
        color='black',
        lw=2,
        linestyle='--',
        label='init'
    )

    legend_handles.append(init_handle)

    l1_handle = Line2D([0], [0], marker='o', color='w', markerfacecolor='gold', markeredgecolor='black', markersize=10, label='L1')
    l2_handle = Line2D([0], [0], marker='o', color='w', markerfacecolor='lightblue', markeredgecolor='black', markersize=10, label='L2')
    l3_handle = Line2D([0], [0], marker='o', color='w', markerfacecolor='purple', markeredgecolor='black', markersize=10, label='L3')
    legend_handles.extend([l1_handle, l2_handle, l3_handle])

    # libration points
    l1, l2, l3 = manifolds_config_list[0].config.system.compute_libration_points(1e-10)
    l1 = l1[0]
    l2 = l2[0]
    l3 = l3[0]
    ax.scatter(l1, 0, s=60, color='gold', edgecolor='black', zorder=10, label='L1')
    ax.scatter(l2, 0, s=60, color='lightblue', edgecolor='black', zorder=10, label='L2')
    ax.scatter(l3, 0, s=60, color='purple', edgecolor='black', zorder=10, label='L3')

    # Earth
    r_p = manifolds_config_list[0].config.system.r1_normalized
    primary_center = (-mu, 0)
    primary = Circle(primary_center, r_p, facecolor='deepskyblue', edgecolor='black', lw=1, zorder=10)
    ax.add_patch(primary)
    primary_handle = Line2D([0], [0], marker='o', color='w', markerfacecolor='deepskyblue', markeredgecolor='black', markersize=12, label=primary_label)
    legend_handles.append(primary_handle)

    # moon
    r_s = manifolds_config_list[0].config.system.r2_normalized
    secondary_center = (1 - mu, 0)
    secondary = Circle(secondary_center, r_s, facecolor='darkgray', edgecolor='black', lw=1, zorder=10)
    ax.add_patch(secondary)
    secondary_handle = Line2D([0], [0], marker='o', color='w', markerfacecolor='darkgray', markeredgecolor='black', markersize=12, label=secondary_label)
    legend_handles.append(secondary_handle)

    # Poincare Maps
    # U1
    ax.plot([-mu, x_lim[1]], [0, 0], color='black', lw=2)
    plt.text((-mu + x_lim[1]) / 2, 0.02, f"U1")
    # U2
    ax.plot([1 - mu, 1 - mu], [0, y_lim[1]], color='black', lw=2)
    plt.text(1 - mu + 0.01, y_lim[1] / 2, f"U2")
    # U3
    ax.plot([1 - mu, 1 - mu], [0, y_lim[0]], color='black', lw=2)
    plt.text(1 - mu + 0.01, y_lim[0] / 2, f"U3")
    # U4
    ax.plot([xmin, x_lim[0]], [0, 0], color='black', lw=2)
    plt.text((xmin + x_lim[0]) / 2, 0.02, f"U4")

    ax.axis('equal')

    ax.set_xlabel("x [non-dimensional]")
    ax.set_ylabel("y [non-dimensional]")

    ax.legend(handles=legend_handles, fontsize=14)
    legend_handles.extend([secondary])

    plt.show()
