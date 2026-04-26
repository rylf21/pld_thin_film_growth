#!/usr/bin/env python
# coding: utf-8


import numpy as np
from scipy.integrate import odeint
# from scipy.optimize import minimize
# from scipy.integrate import solve_ivp

class MultiLayerCoverageModel:
    """
    A class to model a multilayer thin film coverage system using ODEs
    to simulate and fit experimental data related to layer coverage and contrast.
    """
    def __init__(self, initial_rates, num_layers, layer_contrasts, shared_params=False):
        self.initial_rates = initial_rates
        self.num_layers = int(num_layers)
        self.layer_contrasts = layer_contrasts
        self.shared_params = shared_params
        
    def coverage_model_system(self, y, t, *params):
        """
        Defines the system of ODEs that models the multilayer coverage process.
        """
        dydt = np.zeros(self.num_layers)
        if self.shared_params:
            if len(params) != 4:
                raise ValueError("Shared parameter mode requires exactly 4 parameters: "
                                 "[nucleation_rate0, growth_rate0, shared_nucleation, shared_growth].")
            first_nucleation, first_growth, shared_nucleation, shared_growth = params
            for i in range(self.num_layers):
                if i == 0:
                    dydt[i] = first_nucleation * (1 - y[i]) + first_growth * (1 - y[i]) * y[i]
                else:
                    dydt[i] = shared_nucleation * (y[i-1] - y[i]) + shared_growth * (y[i-1] - y[i]) * y[i]
        else:
            if len(params) != 2 * self.num_layers:
                raise ValueError("Full parameter mode requires exactly 2*num_layers parameters.")
            for i in range(self.num_layers):
                if i == 0:
                    dydt[i] = params[2*i] * (1 - y[i]) + params[2*i+1] * (1 - y[i]) * y[i]
                else:
                    dydt[i] = params[2*i] * (y[i-1] - y[i]) + params[2*i+1] * (y[i-1] - y[i]) * y[i]
        return dydt
    
    def convert_to_contrast(self, dydt):
        """
        Converts the ODE results into contrast values, taking into account the contrast 
        contribution of each layer.
        """
        contrast = np.zeros(dydt.shape[0])
        for i in range(dydt.shape[1]):
            if i == 0:
                contrast += dydt[:, i] * self.layer_contrasts[i]
            else:
                contrast += dydt[:, i] * (self.layer_contrasts[i] - self.layer_contrasts[i-1])
        return contrast

    def _arrhenius(self, init_rate, temperature_K):
        return init_rate * np.exp((-0.055/8.617e-5) * (1/temperature_K - 1/300))
    
    def _pressure_effect(self, pressure):
        p_crit = 50
        alpha = 0.012
        beta = 0.1
        softplus = (1 / beta) * np.log1p(np.exp(beta * (pressure - p_crit)))
        return np.exp(-alpha * softplus)
        
    def get_rates(self, initial_rates, temperature_K, pressure_mTorr, rep_rate):
        """
        Updates the kinetic parameters based on the current temperature, pressure, and rep_rate.
        """
        init_kn0, init_kgr0, init_kn1, init_kgr2 = tuple(initial_rates)
        init_rates_array = np.array([init_kn0, init_kgr0, init_kn1, init_kgr2])
        rates = (self._arrhenius(init_rates_array, temperature_K) *
                 self._pressure_effect(pressure_mTorr) *
                 rep_rate)
        return rates

    def _get_rates(self, t, t_array, temp_array, pressure_array, rep_rate_array):
        """
        Interpolates the external conditions at a scalar time t and computes the updated kinetic parameters.
        """
        T = np.interp(t, t_array, temp_array)
        p = np.interp(t, t_array, pressure_array)
        r = np.interp(t, t_array, rep_rate_array)
        kinetic_params = self.get_rates(self.initial_rates, T, p, r)
        return kinetic_params
    
    def coverage_model_system_timevarying(self, y, t, t_array, temp_array, pressure_array, rep_rate_array):
        """
        Time-dependent derivative function that updates kinetic parameters at each time point.
        """
        kinetic_params = self._get_rates(t, t_array, temp_array, pressure_array, rep_rate_array)
        return self.coverage_model_system(y, t, *kinetic_params)
    
    def simulate_curve(self, t, parameters=None, t_array=None, temp_array=None, pressure_array=None, rep_rate_array=None):
        """
        Simulates the system. If arrays for temperature, pressure, and rep_rate are provided,
        the kinetic parameters are updated at each time point using get_rates.
        
        Parameters:
        -----------
        t : array-like
            Time points for the ODE integration.
        parameters : array-like, optional
            Fixed kinetic parameters (used if temperature/pressure/rep_rate arrays are not provided).
        t_array, temp_array, pressure_array, rep_rate_array : array-like, optional
            Arrays of the same length as t containing time-varying external conditions.
        
        Returns:
        --------
        coverage : array-like
            Simulated coverage for each layer over time.
        contrast : array-like
            Simulated contrast based on the coverage and layer contrasts.
        kinetic_params_array : array-like
            An array of kinetic parameter arrays computed at each time point.
        """
        y0 = [0] * self.num_layers
        if t_array is not None and temp_array is not None and pressure_array is not None and rep_rate_array is not None:
            # Use the time-varying derivative function.
            coverage = odeint(self.coverage_model_system_timevarying, y0, t,
                              args=(t_array, temp_array, pressure_array, rep_rate_array))
            # Compute kinetic parameters at each time point.
            kinetic_params_array = np.array([self._get_rates(ti, t_array, temp_array, pressure_array, rep_rate_array)
                                             for ti in t])
        elif parameters is not None:
            # Use constant kinetic parameters.
            coverage = odeint(self.coverage_model_system, y0, t, args=tuple(parameters))
            kinetic_params_array = np.array([parameters for _ in t])
        else:
            raise ValueError("Either fixed parameters or time-varying arrays must be provided.")
        
        contrast = self.convert_to_contrast(coverage)
        return coverage, contrast, kinetic_params_array

    def simulate_curve_t(self, t, fn,  temp = None, pressure =None, rep_rate =None):
        """
        Simulates the system. If values for temperature, pressure, and rep_rate are provided,
        the kinetic parameters are updated at each time point using get_rates.
        
        Parameters:
        -----------
        t : array-like
            Time points for the ODE integration.
        yn : solution at time tn
        Returns:
        --------
        coverage : Simulated coverage for each layer over time.
        contrast : Simulated contrast based on the coverage and layer contrasts.
        kinetic_params_array :  An array of kinetic parameter arrays computed at each time point.
        """
        y0 = fn # [0] * self.num_layers
        kinetic_params = self.get_rates(self.initial_rates, temp, pressure, rep_rate)
        # kinetic_params = np.asarray(kinetic_params, dtype=float).ravel()
        coverage = odeint(self.coverage_model_system, y0, t, tuple(kinetic_params))

        contrast = self.convert_to_contrast(coverage)

        return coverage, contrast, kinetic_params

def propagate_one_step(model, t, i, controls_slice, prev_cov_slice):
    """
    Propagate one particle one step using your model.simulate_curve_t
    from i-1 to i with controls & previous coverage for that particle.
    controls_slice: (T[i-1:i], P[i-1:i], R[i-1:i])
    prev_cov_slice: coverage at i-1 for that particle (shape (n_layers,))
    Returns (coverage_i, contrast_i, theta_i) single-step outputs.
    """
    Ti, Pi, Ri = controls_slice
    # model.simulate_curve_t expected to return (coverage, contrast, theta_seq)
    cov_arr, cr_arr, th_arr = model.simulate_curve_t(
        t=t[i-1:i+1],
        fn=prev_cov_slice,
        temp=Ti,
        pressure=Pi,
        rep_rate=Ri
    )
    return cov_arr[1].copy(), cr_arr.copy(), th_arr.copy()
    #cov_arr[1].copy(), cr_arr[1].copy(), th_arr[1].copy()

# In[ ]:




