"""Generate a dataset of BBH waveform modes for surrogate modeling.

Samples the intrinsic parameters theta from the standard bilby precessing-BBH
prior and generates the frequency-domain modes with IMRPhenomXPHM via lalsimulation.
The luminosity distance is fixed to 100 Mpc
and the geocentric time to 0. Results are stored in a single .npz file.

Dependencies (both pip-installable): bilby, lalsuite, gwpy.

Usage:
    python generate_modes_dataset.py --n-samples 1000 --n-processes 4
"""

import argparse
from multiprocessing import Pool

import numpy as np
import bilby
from bilby.core.utils import random
from bilby.core.prior import Sine, Uniform
from bilby.gw.prior import UniformInComponentsChirpMass, UniformInComponentsMassRatio
from lalsimulation.gwsignal import gwsignal_get_waveform_generator
import lalsimulation.gwsignal.core.waveform as wfm
import astropy.units as u

FIXED_PARAMETERS = dict(luminosity_distance=100.0, geocent_time=0.0)


def build_prior():
    """Intrinsic part of the standard precessing-BBH prior (bilby defaults).

    Only the 10 parameters the polarizations depend on are sampled; the
    extrinsic parameters (ra, dec, psi) only enter the detector response,
    and luminosity_distance / geocent_time are fixed via FIXED_PARAMETERS.
    """
    return bilby.core.prior.PriorDict(
        dict(
            chirp_mass=UniformInComponentsChirpMass(minimum=25.0, maximum=100.0),
            mass_ratio=UniformInComponentsMassRatio(minimum=0.125, maximum=1.0),
            a_1=Uniform(minimum=0.0, maximum=0.99),
            a_2=Uniform(minimum=0.0, maximum=0.99),
            tilt_1=Sine(),
            tilt_2=Sine(),
            phi_12=Uniform(minimum=0.0, maximum=2 * np.pi, boundary="periodic"),
            phi_jl=Uniform(minimum=0.0, maximum=2 * np.pi, boundary="periodic"),
            theta_jn=Sine(),
            phase=Uniform(minimum=0.0, maximum=2 * np.pi, boundary="periodic"),
        )
    )


def build_mode_generator(args):
    return gwsignal_get_waveform_generator("IMRPhenomXPHM")


# Each worker process builds its own WaveformGenerator once at startup.
_worker_generator = None


def _init_worker(args):
    global _worker_generator
    bilby.core.utils.setup_logger(log_level="WARNING")
    _worker_generator = build_mode_generator(args)


def convert_params(params):
    """Convert bilby parametization for polarizations
    to lalsimulation mode parametrization"""

    # Mass conversion: chirp_mass, mass_ratio -> mass_1, mass_2
    mass_1, mass_2 = bilby.gw.conversion.chirp_mass_and_mass_ratio_to_component_masses(
        chirp_mass=params["chirp_mass"], mass_ratio=params["mass_ratio"]
    )
    del params["mass_ratio"]
    del params["chirp_mass"]
    iota, spin1x, spin2x, spin1y, spin2y, spin1z, spin2z = (
        bilby.gw.conversion.bilby_to_lalsimulation_spins(
            params["theta_jn"],
            params["phi_jl"],
            params["tilt_1"],
            params["tilt_2"],
            params["phi_12"],
            params["a_1"],
            params["a_2"],
            mass_1,
            mass_2,
            params["f22_ref"],
            params["phase"],
        )
    )
    params["mass1"] = mass_1 * u.solMass
    params["mass2"] = mass_2 * u.solMass
    params["spin1x"] = spin1x * u.dimensionless_unscaled
    params["spin2x"] = spin2x * u.dimensionless_unscaled
    params["spin1y"] = spin1y * u.dimensionless_unscaled
    params["spin2y"] = spin2y * u.dimensionless_unscaled
    params["spin1z"] = spin1z * u.dimensionless_unscaled
    params["spin2z"] = spin2z * u.dimensionless_unscaled
    # del params["theta_jn"]
    # del params["phi_jl"]
    del params["tilt_1"]
    del params["tilt_2"]
    del params["phi_12"]
    del params["a_1"]
    del params["a_2"]
    del params["phase"]
    # Distance
    params["distance"] = params["luminosity_distance"] * u.Mpc
    del params["luminosity_distance"]
    # Frequency
    params["f22_ref"] = params["f22_ref"] * u.Hz
    params["f22_start"] = params["f22_start"] * u.Hz
    params["f_max"] = params["f_max"] * u.Hz
    params["deltaF"] = params["deltaF"] * u.Hz

    # Sky position
    params["inclination"] = params["theta_jn"] * u.rad
    params["phi_ref"] = 1.3 * u.rad
    params["longAscNodes"] = np.pi / 2 * u.rad - params["phi_jl"] * u.rad
    del params["theta_jn"]
    del params["phi_jl"]

    params["eccentricity"] = 0.0 * u.dimensionless_unscaled
    params["meanPerAno"] = 0.0 * u.rad
    params["condition"] = 0
    del params["geocent_time"]
    return params


def _generate_modes(params):
    params = convert_params(params)
    modes = wfm.GenerateFDModes(params, _worker_generator)

    pols = modes(params["inclination"], params["longAscNodes"])

    polarizations = wfm.GenerateFDWaveform(params, _worker_generator)
    print(np.mean(np.abs(pols.hp[4096:] - polarizations.hp)))
    return modes, polarizations


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int, default=100)
    parser.add_argument("--n-processes", type=int, default=1)
    parser.add_argument("--outfile", type=str, default="waveform_dataset.npz")
    parser.add_argument(
        "--duration",
        type=float,
        default=4.0,
        help="Segment duration in s; sets df = 1/duration.",
    )
    parser.add_argument(
        "--sampling-frequency",
        type=float,
        default=2048.0,
        help="Sets f_max = sampling_frequency / 2.",
    )
    parser.add_argument("--f-min", type=float, default=20.0)
    parser.add_argument("--f-ref", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def store_modes(modes, container, i):
    container[0, i] = modes[2, -2]
    container[1, i] = modes[2, -1]
    container[2, i] = modes[2, 0]
    container[3, i] = modes[2, 1]
    container[4, i] = modes[2, 2]
    container[5, i] = modes[3, -3]
    container[6, i] = modes[3, -2]
    container[7, i] = modes[3, -1]
    container[8, i] = modes[3, 0]
    container[9, i] = modes[3, 1]
    container[10, i] = modes[3, 2]
    container[11, i] = modes[3, -3]
    container[12, i] = modes[4, -4]
    container[13, i] = modes[4, -3]
    container[14, i] = modes[4, -2]
    container[15, i] = modes[4, -1]
    container[16, i] = modes[4, 0]
    container[17, i] = modes[4, 1]
    container[18, i] = modes[4, 2]
    container[19, i] = modes[4, 3]
    container[20, i] = modes[4, 4]


def main():
    args = parse_args()
    random.seed(args.seed)

    prior = build_prior()
    samples = prior.sample(args.n_samples)
    parameter_names = sorted(samples.keys())
    theta = np.stack([samples[name] for name in parameter_names], axis=1)
    freq_params = dict(
        f22_ref=args.f_ref,
        f22_start=args.f_min,
        f_max=args.sampling_frequency / 2,
        deltaF=1.0 / args.duration,
    )
    parameter_list = [
        dict(zip(parameter_names, row), **FIXED_PARAMETERS, **freq_params)
        for row in theta
    ]

    n_freqs_modes = int(2 * args.duration * args.sampling_frequency) // 2 + 1
    n_freqs_pols = int(args.duration * args.sampling_frequency) // 2 + 1

    print("n_freqs_modes:", n_freqs_modes)
    print("n_freqs_pols:", n_freqs_pols)
    h_lm = np.zeros((21, args.n_samples, n_freqs_modes), dtype=np.complex128)
    h_plus = np.zeros((args.n_samples, n_freqs_pols), dtype=np.complex128)
    h_cross = np.zeros((args.n_samples, n_freqs_pols), dtype=np.complex128)

    if args.n_processes > 1:
        with Pool(args.n_processes, initializer=_init_worker, initargs=(args,)) as pool:
            results = pool.imap(_generate_modes, parameter_list, chunksize=10)
            for i, (modes, polarizations) in enumerate(results):
                store_modes(modes, h_lm, i)
                h_plus[i] = polarizations.hp
                h_cross[i] = polarizations.hc
                if (i + 1) % 100 == 0 or i + 1 == args.n_samples:
                    print(f"Generated {i + 1}/{args.n_samples} waveforms")
    else:
        _init_worker(args)
        for i, parameters in enumerate(parameter_list):
            modes, polarizations = _generate_modes(parameters)
            store_modes(modes, h_lm, i)
            h_plus[i] = polarizations.hp
            h_cross[i] = polarizations.hc
            if (i + 1) % 100 == 0 or i + 1 == args.n_samples:
                print(f"Generated {i + 1}/{args.n_samples} modes")

    frequencies = modes["frequency_array"]  # np.arange(n_freqs) / args.duration
    np.savez(
        args.outfile,
        theta=theta,
        parameter_names=np.array(parameter_names),
        frequencies=frequencies,
        h_plus=h_plus,
        h_cross=h_cross,
        modes=modes,
        h_2minus2=h_lm[0],
        h_2minus1=h_lm[1],
        h_20=h_lm[2],
        h_21=h_lm[3],
        h_22=h_lm[4],
        h_3minus3=h_lm[5],
        h_3minus2=h_lm[6],
        h_3minus1=h_lm[7],
        h_30=h_lm[8],
        h_31=h_lm[9],
        h_32=h_lm[10],
        h_33=h_lm[11],
        h_4minus4=h_lm[12],
        h_4minus3=h_lm[13],
        h_4minus2=h_lm[14],
        h_4minus1=h_lm[15],
        h_40=h_lm[16],
        h_41=h_lm[17],
        h_42=h_lm[18],
        h_43=h_lm[19],
        h_44=h_lm[20],
        f_min=args.f_min,
        f_ref=args.f_ref,
        duration=args.duration,
        sampling_frequency=args.sampling_frequency,
        seed=args.seed,
        **FIXED_PARAMETERS,
    )
    print(f"Saved dataset to {args.outfile}")
    print(f"  theta:   {theta.shape}  (columns: {', '.join(parameter_names)})")
    print(f"  h_lm:  {h_lm[0].shape} (complex, df = {1 / args.duration} Hz)")
    print("  2 <= l <= 4, -l <= m <= l")
    print(f"  fixed:   {FIXED_PARAMETERS}")


if __name__ == "__main__":
    main()
