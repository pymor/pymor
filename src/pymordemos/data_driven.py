# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

import time
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from cyclopts import App

from pymor.algorithms.ml.vkoga import GaussianKernel, VKOGARegressor
from pymor.basic import *
from pymor.core.config import config
from pymor.core.exceptions import SklearnMissingError, TorchMissingError
from pymor.models.examples import two_dimensional_parametric_diffusion
from pymor.reductors.data_driven import DataDrivenReductor

TAGS = ('stationary', 'linear', 'parametric', 'pod', 'data-driven', 'machine-learning', 'builtin-discretizer')

app = App(help_on_error=True, help_format='plaintext')

@app.default
def main(
    regressor: Literal['fcnn', 'vkoga', 'gpr'],
    grid_intervals: int,
    training_samples: int,
    /, *,
    vis: bool = False,
    validation_ratio: float = 0.1,
    input_scaling: bool = False,
    output_scaling: bool = False
):
    """Model order reduction with machine learning methods (approach by Hesthaven and Ubbiali).

    This demo builds reduced order models for a parametric diffusion problem using machine
    learning methods. The full-order model is given
    by :func:`~pymor.models.examples.two_dimensional_parametric_diffusion`. First, the full-order
    solutions and outputs are computed for randomly sampled training parameters, and a reduced
    basis is computed from the solution snapshots by POD (:func:`~pymor.algorithms.pod.pod`).
    Then, two instances of :class:`~pymor.reductors.data_driven.DataDrivenReductor` are trained,
    one mapping the parameter to the reduced coefficients of the solution and one mapping the
    parameter to the output. One of the following regressors can be selected:

    - a fully connected neural network using PyTorch
      ('fcnn', :class:`~pymor.algorithms.ml.nn.regressor.NeuralNetworkRegressor`),
    - the vectorial kernel orthogonal greedy algorithm
      ('vkoga', :class:`~pymor.algorithms.ml.vkoga.regressor.VKOGARegressor`), or
    - Gaussian process regression using scikit-learn ('gpr').

    Optionally, the inputs and outputs of the regressors are scaled using scikit-learn's
    ``MinMaxScaler``. Starting with a single training sample, the training data is extended one
    sample at a time. After each extension, the reduced order models are evaluated on a set of
    random test parameters. The plots show the relative errors and speedups of the solution and
    output approximations over the number of training samples.

    See :doc:`/tutorial_mor_with_ml` for background on machine learning methods for model order
    reduction. For instationary problems, see :ref:`cyclopts-pymor-demo-data_driven_instationary`,
    and for a full-order model discretized with FEniCS,
    see :ref:`cyclopts-pymor-demo-data_driven_fenics`.

    Parameters
    ----------
    regressor
        Regressor to use. Options are neural networks using PyTorch, pyMOR's VKOGA algorithm
        or Gaussian process regression using scikit-learn.
    grid_intervals
        Grid interval count.
    training_samples
        Number of samples used for computing the reduced basis and training the regressor.
    vis
        Visualize full order solution and reduced solution for a test set.
    validation_ratio
        Ratio of training data used for validation of the neural networks.
    input_scaling
        Scale the input of the regressor (i.e. the parameter).
    output_scaling
        Scale the output of the regressor (i.e. reduced coefficients or output quantity).
    """
    if regressor == 'fcnn' and not config.HAVE_TORCH:
        raise TorchMissingError
    elif (regressor == 'gpr' or input_scaling or output_scaling) and not config.HAVE_SKLEARN:
        raise SklearnMissingError

    fom = two_dimensional_parametric_diffusion(diameter=1./grid_intervals)
    parameter_space = fom.parameters.space((0.1, 1))

    training_parameters = parameter_space.sample_randomly(training_samples)
    test_parameters = parameter_space.sample_randomly(10)

    if regressor == 'fcnn':
        from pymor.algorithms.ml.nn import NeuralNetworkRegressor
        regressor_solution = NeuralNetworkRegressor(validation_ratio=validation_ratio)
        regressor_output = NeuralNetworkRegressor(validation_ratio=validation_ratio)
    elif regressor == 'vkoga':
        kernel = GaussianKernel(length_scale=1.0)
        regressor_solution = VKOGARegressor(kernel=kernel, criterion='fp', max_centers=30, tol=1e-6, reg=1e-12)
        regressor_output = VKOGARegressor(kernel=kernel, criterion='fp', max_centers=30, tol=1e-6, reg=1e-12)
    elif regressor == 'gpr':
        from sklearn.gaussian_process import GaussianProcessRegressor
        regressor_solution = GaussianProcessRegressor()
        regressor_output = GaussianProcessRegressor()

    if input_scaling or output_scaling:
        from sklearn.preprocessing import MinMaxScaler
    if input_scaling:
        input_scaler_solution = MinMaxScaler()
        input_scaler_output = MinMaxScaler()
    else:
        input_scaler_solution = None
        input_scaler_output = None
    if output_scaling:
        output_scaler_solution = MinMaxScaler()
        output_scaler_output = MinMaxScaler()
    else:
        output_scaler_solution = None
        output_scaler_output = None

    training_outputs = []
    training_snapshots = fom.solution_space.empty(reserve=len(training_parameters))
    for mu in training_parameters:
        res = fom.compute(solution=True, output=True, mu=mu)
        training_snapshots.append(res['solution'])
        training_outputs.append(res['output'][:, 0])
    training_outputs = np.array(training_outputs)

    RB, _ = pod(training_snapshots, l2_err=1e-5)
    projected_training_snapshots = training_snapshots.inner(RB)

    reductor = DataDrivenReductor(training_parameters[:1], projected_training_snapshots[:1],
                                  regressor=regressor_solution, target_quantity='solution',
                                  input_scaler=input_scaler_solution,
                                  output_scaler=output_scaler_solution)
    rom = reductor.reduce()

    output_reductor = DataDrivenReductor(training_parameters[:1], training_outputs[:1],
                                         regressor=regressor_output, target_quantity='output',
                                         input_scaler=input_scaler_output, output_scaler=output_scaler_output)
    output_rom = output_reductor.reduce()

    print(f'Performing test on parameter set of size {len(test_parameters)} ...')
    U = fom.solution_space.empty(reserve=len(test_parameters))
    timings_fom = []
    outputs = []
    output_timings_fom = []
    for mu in test_parameters:
        tic = time.perf_counter()
        U.append(fom.solve(mu))
        time_fom = time.perf_counter() - tic
        timings_fom.append(time_fom)

        tic = time.perf_counter()
        outputs.append(fom.output(mu=mu))
        output_time_fom = time.perf_counter() - tic
        output_timings_fom.append(output_time_fom)

    error_statistics = []
    output_error_statistics = []

    speedups = []
    outputs_speedups = []
    for mu, ts, to in zip(training_parameters[1:], projected_training_snapshots[1:], training_outputs[1:],
                          strict=False):
        print(f'Extending training data by {mu}...')
        reductor.extend_training_data([mu], ts.reshape((1, -1)))
        reductor.reduce()
        output_reductor.extend_training_data([mu], to.reshape((1, -1)))
        output_reductor.reduce()

        U_red = fom.solution_space.empty(reserve=len(test_parameters))
        timings_red = []

        outputs_red = []
        output_timings_red = []

        for mu in test_parameters:
            tic = time.perf_counter()
            U_red.append(RB.lincomb(rom.solve(mu).to_numpy()))
            time_red = time.perf_counter() - tic
            timings_red.append(time_red)

            tic = time.perf_counter()
            outputs_red.append(output_rom.output(mu=mu))
            output_time_red = time.perf_counter() - tic
            output_timings_red.append(output_time_red)

        speedups.append(np.array(timings_fom) / np.array(timings_red))
        outputs_speedups.append(np.array(output_timings_fom) / np.array(output_timings_red))

        outputs = np.squeeze(np.array(outputs))
        outputs_red = np.squeeze(np.array(outputs_red))

        outputs_relative_errors = np.abs(outputs - outputs_red) / np.abs(outputs)
        output_error_statistics.append(outputs_relative_errors)
        relative_errors = (U - U_red).norm() / U.norm()
        error_statistics.append(relative_errors)

    fig, axs = plt.subplots(2, 2)
    axs[0, 0].set_xlabel('number of training data points')
    axs[0, 0].set_ylabel('error over test set')
    axs[0, 0].boxplot(np.array(error_statistics).T, patch_artist=True)
    axs[0, 0].semilogy()
    axs[0, 0].set_title('Errors in state approximation')
    axs[0, 1].set_xlabel('number of training data points')
    axs[0, 1].set_ylabel('speedups')
    axs[0, 1].boxplot(np.array(speedups).T, patch_artist=True)
    axs[0, 1].set_title('Speedups of the state approximation')
    axs[1, 0].set_xlabel('number of training data points')
    axs[1, 0].set_ylabel('error over test set')
    output_error_statistics = np.linalg.norm(np.array(output_error_statistics), axis=-1)
    axs[1, 0].boxplot(output_error_statistics.T, patch_artist=True)
    axs[1, 0].semilogy()
    axs[1, 0].set_title('Errors in output approximation')
    axs[1, 1].set_xlabel('number of training data points')
    axs[1, 1].set_ylabel('speedups')
    axs[1, 1].boxplot(np.array(outputs_speedups).T, patch_artist=True)
    axs[1, 1].set_title('Speedups of the output approximation')
    plt.show()


if __name__ == '__main__':
    app()
