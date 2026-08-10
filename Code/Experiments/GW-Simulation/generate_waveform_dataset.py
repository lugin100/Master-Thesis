"""Generate a dataset of BBH waveform polarizations for surrogate modeling.

Samples the intrinsic parameters theta from the standard bilby precessing-BBH
prior and generates the frequency-domain polarizations (h_plus, h_cross) with
IMRPhenomXPHM via lalsimulation. The luminosity distance is fixed to 100 Mpc
and the geocentric time to 0. Results are stored in a single .npz file.

Dependencies (both pip-installable): bilby, lalsuite.

Usage:
    python generate_waveform_dataset.py --n-samples 1000 --n-processes 4
"""

import argparse
from multiprocessing import Pool

import numpy as np
import bilby
from bilby.core.utils import random
from bilby.core.prior import Sine, Uniform
from bilby.gw.prior import UniformInComponentsChirpMass, UniformInComponentsMassRatio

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


def build_waveform_generator(args):
    return bilby.gw.WaveformGenerator(
        duration=args.duration,
        sampling_frequency=args.sampling_frequency,
        frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
        parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
        waveform_arguments={
            "waveform_approximant": args.approximant,
            "reference_frequency": args.f_ref,
            "minimum_frequency": args.f_min,
            "maximum_frequency": args.sampling_frequency / 2,
        },
    )


# Each worker process builds its own WaveformGenerator once at startup.
_worker_generator = None


def _init_worker(args):
    global _worker_generator
    bilby.core.utils.setup_logger(log_level="WARNING")
    _worker_generator = build_waveform_generator(args)


def _generate_polarizations(parameters):
    polarizations = _worker_generator.frequency_domain_strain(parameters)
    return polarizations["plus"], polarizations["cross"]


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
    parser.add_argument("--approximant", type=str, default="IMRPhenomXPHM")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    prior = build_prior()
    samples = prior.sample(args.n_samples)
    parameter_names = sorted(samples.keys())
    theta = np.stack([samples[name] for name in parameter_names], axis=1)
    parameter_list = [
        dict(zip(parameter_names, row), **FIXED_PARAMETERS) for row in theta
    ]

    n_freqs = int(args.duration * args.sampling_frequency) // 2 + 1
    h_plus = np.zeros((args.n_samples, n_freqs), dtype=np.complex128)
    h_cross = np.zeros((args.n_samples, n_freqs), dtype=np.complex128)

    if args.n_processes > 1:
        with Pool(args.n_processes, initializer=_init_worker, initargs=(args,)) as pool:
            results = pool.imap(_generate_polarizations, parameter_list, chunksize=10)
            for i, (hp, hc) in enumerate(results):
                h_plus[i], h_cross[i] = hp, hc
                if (i + 1) % 100 == 0 or i + 1 == args.n_samples:
                    print(f"Generated {i + 1}/{args.n_samples} waveforms")
    else:
        _init_worker(args)
        for i, parameters in enumerate(parameter_list):
            h_plus[i], h_cross[i] = _generate_polarizations(parameters)
            if (i + 1) % 100 == 0 or i + 1 == args.n_samples:
                print(f"Generated {i + 1}/{args.n_samples} waveforms")

    frequencies = np.arange(n_freqs) / args.duration
    np.savez(
        args.outfile,
        theta=theta,
        parameter_names=np.array(parameter_names),
        frequencies=frequencies,
        h_plus=h_plus,
        h_cross=h_cross,
        f_min=args.f_min,
        f_ref=args.f_ref,
        approximant=args.approximant,
        duration=args.duration,
        sampling_frequency=args.sampling_frequency,
        seed=args.seed,
        **FIXED_PARAMETERS,
    )
    print(f"Saved dataset to {args.outfile}")
    print(f"  theta:   {theta.shape}  (columns: {', '.join(parameter_names)})")
    print(f"  h_plus:  {h_plus.shape} (complex, df = {1 / args.duration} Hz)")
    print(f"  h_cross: {h_cross.shape}")
    print(f"  fixed:   {FIXED_PARAMETERS}")


if __name__ == "__main__":
    main()
