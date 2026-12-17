# -*- coding: utf-8 -*-
"""
Foam Equilibrium Calculator
Streamlit interface for the finite-foam liquid fraction model.

Install:
    pip install streamlit numpy matplotlib

Run:
    streamlit run app.py
"""

from io import BytesIO
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st


# ---------------------------------------------------------------------
# MODEL
# ---------------------------------------------------------------------

def calculate_foam(
    h_foam: float,
    phi_0: float,
    R_32: float,
    gamma: float,
    rho: float,
    g: float,
    disp: int,
    Ndata: int,
):
    """Run the original model and return arrays, results and constants."""

    if h_foam <= 0:
        raise ValueError("Foam height must be greater than zero.")
    if R_32 <= 0:
        raise ValueError("Sauter mean bubble radius must be greater than zero.")
    if gamma <= 0 or rho <= 0 or g <= 0:
        raise ValueError("Surface tension, density and gravity must be greater than zero.")
    if Ndata < 20:
        raise ValueError("Ndata must be at least 20.")

    if disp == 1:
        k = 7.3
        phi_c = 0.26
        distribution = "Monodisperse"
    else:
        k = 3.25
        phi_c = 0.36
        distribution = "Polydisperse"

    if not (0 < phi_0 < phi_c):
        raise ValueError(
            f"Initial liquid fraction phi_0 must be between 0 and phi_c "
            f"({phi_c:.3g}) for the selected distribution."
        )

    lc2 = gamma / (rho * g)

    def z_function(phi):
        phi = np.asarray(phi, dtype=float)
        if np.any(phi <= 0) or np.any(phi >= 1):
            raise ValueError("Liquid fraction values must be between 0 and 1.")

        sqrt_phi = np.sqrt(phi)
        sqrt_phi_c = np.sqrt(phi_c)

        term1 = 3 * (-sqrt_phi + sqrt_phi_c)
        term2 = phi_c**2 / sqrt_phi
        term3 = -phi_c**1.5
        log_argument = (
            (sqrt_phi_c - 1) / (sqrt_phi_c + 1)
            * (sqrt_phi + 1) / (sqrt_phi - 1)
        )
        if np.any(log_argument <= 0):
            raise ValueError("Invalid logarithm argument in the model.")

        term4 = (
            1.5 - phi_c - 0.5 * phi_c**2
        ) * np.log(log_argument)

        return lc2 / R_32 * k * (term1 + term2 + term3 + term4)

    phi = np.linspace(1e-5, phi_c, Ndata)
    z_phi = z_function(phi)

    if not np.all(np.isfinite(z_phi)):
        raise ValueError("The model produced non-finite values. Check the parameters.")

    # Cumulative trapezoidal integration
    integral_cumulative = np.zeros(Ndata)
    integral_cumulative[1:] = np.cumsum(
        0.5 * (z_phi[:-1] + z_phi[1:]) * np.diff(phi)
    )

    best_error = np.inf
    best_choice = None

    for i in range(Ndata - 1):
        delta_z_all = z_phi[i] - z_phi[i + 1:]
        candidates = np.where(
            np.abs(delta_z_all - h_foam) < 0.1 * h_foam
        )[0]

        for candidate in candidates:
            j = i + 1 + candidate
            D_phi = phi[j] - phi[i]
            D_z = z_phi[i] - z_phi[j]

            if abs(D_z) < 1e-15:
                continue

            Int_phi = integral_cumulative[j] - integral_cumulative[i]
            TEMP = (Int_phi - D_phi * z_phi[j]) / D_z + phi[i]
            error_current = abs(TEMP - phi_0)

            if error_current < best_error:
                best_error = error_current
                best_choice = (i, j, TEMP)

    if best_choice is None:
        raise ValueError(
            "No suitable profile found. Try increasing Ndata or check the parameters. "
            "The original algorithm searches for a height difference within 10% "
            "of the requested foam height."
        )

    i, j, phi_average = best_choice
    error = phi_average - phi_0

    phi_bottom = phi[i]
    phi_top = phi[j]
    z_bottom = z_phi[i]
    z_top = z_phi[j]

    phi_final = np.linspace(phi_bottom, phi_top, 101)
    z_final = z_function(phi_final) - z_top

    return {
        "h_foam": h_foam,
        "phi_0": phi_0,
        "R_32": R_32,
        "gamma": gamma,
        "rho": rho,
        "g": g,
        "disp": disp,
        "distribution": distribution,
        "k": k,
        "phi_c": phi_c,
        "lc2": lc2,
        "Ndata": Ndata,
        "phi_average": phi_average,
        "error": error,
        "phi_bottom": phi_bottom,
        "phi_top": phi_top,
        "z_bottom": z_bottom,
        "z_top": z_top,
        "phi": phi,
        "z_phi": z_phi,
        "phi_final": phi_final,
        "z_final": z_final,
    }


# ---------------------------------------------------------------------
# EXPORTS
# ---------------------------------------------------------------------

def make_figure_entire(results):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(results["phi"], results["z_phi"], "o-", markersize=2)
    ax.set_title("Liquid fraction profile of large foam")
    ax.set_xlabel("Liquid fraction")
    ax.set_ylabel("z (m)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def make_figure_finite(results):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(
        results["phi_final"], results["z_final"],
        "o", markersize=3, label="Equilibrium profile"
    )
    ax.plot(
        [results["phi_0"], results["phi_0"]],
        [0, results["h_foam"]],
        label="Initial liquid fraction"
    )
    ax.set_title(
        f'Foam height = {results["h_foam"]:g} m; '
        f'R32 = {results["R_32"]:g} m; '
        f'phi0 = {results["phi_0"]:g}; '
        f'Error = {results["error"]:.6g}'
    )
    ax.set_xlabel("Liquid fraction")
    ax.set_ylabel("Foam height (m)")
    ax.set_xlim(0, results["phi_c"])
    ax.set_ylim(0, results["h_foam"])
    ax.legend()
    ax.grid(False)
    fig.tight_layout()
    return fig


def make_figure_comparison(results):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(
        results["phi"], results["z_phi"],
        linewidth=2, label="Large foam"
    )
    ax.plot(
        results["phi_final"], results["z_final"],
        linewidth=2, label="Finite foam"
    )
    ax.set_xlabel("Liquid fraction, φ")
    ax.set_ylabel("Height, z (m)")
    ax.set_title("Comparison of liquid fraction profiles")
    ax.legend()
    ax.grid(False)
    fig.tight_layout()
    return fig


def figure_to_tiff(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format="tiff", dpi=300, bbox_inches="tight")
    buffer.seek(0)
    return buffer.getvalue()


def make_results_txt(r):
    lines = [
        "FOAM EQUILIBRIUM CALCULATOR",
        "==========================",
        f"Calculation date: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "INPUT PARAMETERS",
        "----------------",
        f"Foam height (m): {r['h_foam']:.10g}",
        f"Initial liquid fraction: {r['phi_0']:.10g}",
        f"Sauter mean bubble radius R32 (m): {r['R_32']:.10g}",
        f"Surface tension (N/m): {r['gamma']:.10g}",
        f"Liquid density (kg/m3): {r['rho']:.10g}",
        f"Gravity (m/s2): {r['g']:.10g}",
        f"Bubble size distribution: {r['distribution']}",
        f"k: {r['k']:.10g}",
        f"Critical liquid fraction phi_c: {r['phi_c']:.10g}",
        f"Number of data points: {r['Ndata']}",
        f"Capillary length squared lc2 (m2): {r['lc2']:.10g}",
        "",
        "NUMERICAL RESULTS",
        "-----------------",
        f"Final average liquid fraction: {r['phi_average']:.12g}",
        f"Initial liquid fraction: {r['phi_0']:.12g}",
        f"Error (final - initial): {r['error']:.12g}",
        f"Absolute error: {abs(r['error']):.12g}",
        f"Bottom liquid fraction: {r['phi_bottom']:.12g}",
        f"Top liquid fraction: {r['phi_top']:.12g}",
        f"Bottom z coordinate (m): {r['z_bottom']:.12g}",
        f"Top z coordinate (m): {r['z_top']:.12g}",
        "",
        "FINAL PROFILE DATA",
        "------------------",
        "Liquid_fraction    Height_m",
    ]
    lines.extend(
        f"{p:.12g}    {z:.12g}"
        for p, z in zip(r["phi_final"], r["z_final"])
    )
    return ("\n".join(lines) + "\n").encode("utf-8")


# ---------------------------------------------------------------------
# STREAMLIT USER INTERFACE
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="Foam Equilibrium Calculator",
    page_icon="🫧",
    layout="wide",
)

st.title("Foam Equilibrium Calculator")
st.caption("Liquid fraction profile of a finite foam")

with st.sidebar:
    st.header("Input parameters")
    h_foam = st.number_input(
        "Foam height (m)", min_value=0.000001,
        value=0.05, format="%.6f"
    )
    phi_0 = st.number_input(
        "Initial liquid fraction", min_value=0.000001,
        max_value=0.999999, value=0.1, format="%.6f"
    )
    R_32 = st.number_input(
        "Sauter mean bubble radius R32 (m)",
        min_value=0.000000001, value=0.0001, format="%.8f"
    )
    gamma = st.number_input(
        "Surface tension (N/m)", min_value=0.000001,
        value=0.034, format="%.6f"
    )
    rho = st.number_input(
        "Liquid density (kg/m³)", min_value=0.000001,
        value=1000.0, format="%.3f"
    )
    g = st.number_input(
        "Gravity (m/s²)", min_value=0.000001,
        value=9.81, format="%.5f"
    )
    distribution_label = st.selectbox(
        "Bubble size distribution",
        ["Polydisperse", "Monodisperse"],
    )
    disp = 0 if distribution_label == "Polydisperse" else 1
    Ndata = st.number_input(
        "Number of data points (Ndata)",
        min_value=20, max_value=10000, value=200, step=100
    )

calculate = st.button("Calculate", type="primary", use_container_width=True)

if calculate:
    try:
        results = calculate_foam(
            h_foam=h_foam,
            phi_0=phi_0,
            R_32=R_32,
            gamma=gamma,
            rho=rho,
            g=g,
            disp=disp,
            Ndata=int(Ndata),
        )
        st.session_state["foam_results"] = results
    except Exception as exc:
        st.session_state.pop("foam_results", None)
        st.error(str(exc))

results = st.session_state.get("foam_results")

if results is None:
    st.info("Enter the physical parameters in the sidebar, then click Calculate.")
else:
    st.success("Calculation completed.")
    st.subheader("Numerical results")

    c1, c2, c3 = st.columns(3)
    c1.metric("Final average liquid fraction", f"{results['phi_average']:.6g}")
    c2.metric("Initial liquid fraction", f"{results['phi_0']:.6g}")
    c3.metric("Error (final − initial)", f"{results['error']:.3g}")

    c4, c5 = st.columns(2)
    c4.metric("Bottom liquid fraction", f"{results['phi_bottom']:.6g}")
    c5.metric("Top liquid fraction", f"{results['phi_top']:.6g}")

    st.subheader("Graphs")
    fig1 = make_figure_entire(results)
    fig2 = make_figure_finite(results)
    fig3 = make_figure_comparison(results)

    tab1, tab2, tab3 = st.tabs([
        "Entire profile", "Finite foam profile", "Large vs finite foam"
    ])
    with tab1:
        st.pyplot(fig1, use_container_width=True)
    with tab2:
        st.pyplot(fig2, use_container_width=True)
    with tab3:
        st.pyplot(fig3, use_container_width=True)

    st.subheader("Download results")
    txt_data = make_results_txt(results)

    d1, d2, d3, d4 = st.columns(4)
    d1.download_button(
        "Download TXT results",
        data=txt_data,
        file_name="Foam_Equilibrium_Results.txt",
        mime="text/plain",
        use_container_width=True,
    )
    d2.download_button(
        "Entire profile (TIFF)",
        data=figure_to_tiff(fig1),
        file_name="EntireProfile.tiff",
        mime="image/tiff",
        use_container_width=True,
    )
    d3.download_button(
        "Finite profile (TIFF)",
        data=figure_to_tiff(fig2),
        file_name="FiniteFoamProfile.tiff",
        mime="image/tiff",
        use_container_width=True,
    )
    d4.download_button(
        "Comparison (TIFF)",
        data=figure_to_tiff(fig3),
        file_name="ProfileComparison.tiff",
        mime="image/tiff",
        use_container_width=True,
    )

    plt.close(fig1)
    plt.close(fig2)
    plt.close(fig3)

st.divider()
st.caption(
    "Scientific note: The model implemented in this interface is based on "
    "the model proposed by Maestro et al. Try different values of "
    "Ndata to check numerical convergence and verify that the reported error "
    "is sufficiently small."
)
