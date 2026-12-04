# Licensed under a 3-clause BSD style license - see LICENSE and LICENSE-Gammapy
#
# This file contains original code and code adapted from Gammapy.
#
# Portions of this file are derived from Gammapy:
# https://github.com/gammapy/gammapy
#
# The original Gammapy code is licensed under the BSD 3-Clause License.
# Copyright notices and license conditions applicable to that code
# are preserved in accordance with the original license.
# See LICENSE-Gammapy for licensing information.
#
# Modifications and additional code:
# Copyright (c) 2026, Matheus Genaro Dantas Xavier
# See LICENSE for licensing information.

from gammapy.stats.fit_statistics import FitStatistic
from gammapy.stats.fit_statistics_cython import TRUNCATION_VALUE
from basil.statistics.fit_statistics_cython import basil_logsum_cython
from basil.utils import log_sum
import numpy as np
import math

def basil_posterior(n_on, mu_sig, energy, dict_logprod):
    '''
       Compute -2*log() of the marginal likelihood (posterior of mu_sig)
       
    '''

    res = np.zeros(n_on.shape)

    # Loop in energy bins
    for i in range(len(n_on)):
        logprod = dict_logprod[str(energy[i])]
        # Loop in n_s (0 to n_on)
        mu_s = mu_sig[i][0][0]
        if mu_s > 0:  # avoid 0**0 case
            res[i][0][0] = log_sum(logprod + np.linspace(0,len(logprod)-1, len(logprod))*math.log(mu_s)) - mu_s
        elif mu_s == 0:
            res[i][0][0] = logprod[0]
        else:
            res[i][0][0] = -np.inf
    return -2 * res



class BASiLFitStatistic(FitStatistic):
    """BASiL fit statistic class for ON-OFF Poisson measurements.
    
    Code structure extracted from Gammapy."""

    @classmethod
    def stat_array_dataset(cls, dataset):
        """Statistic function value per bin given the current model parameters."""
        
        counts, counts_off, alpha = (
            dataset.counts.data,
            dataset.counts_off.data,
            dataset.alpha.data,
        )
        npred_signal = dataset.npred_signal().data

        on_stat_ = basil_posterior(
            n_on=counts,
            mu_sig=npred_signal,
            energy=dataset.counts.geom.axes["energy"].center.value,
            dict_logprod=dataset.dict_logprod,
        )
        
        return np.nan_to_num(on_stat_)

    @classmethod
    def stat_sum_dataset(cls, dataset):
        """Statistic function value per bin given the current model parameters."""
        if dataset.counts_off is None and not np.any(dataset.mask_safe.data):
            return 0
        else:
            stat_array = cls.stat_array_dataset(dataset)
            if dataset.mask is not None:
                stat_array = stat_array[dataset.mask.data]
            return np.sum(stat_array)



def BASiL_3D_logsum(n_on, mu_s, mu_b, logcomb, truncation_value=TRUNCATION_VALUE):
    r"""BASiL statistics for 3D case.
    """
    n_on = np.asanyarray(n_on)
    mu_s = np.asanyarray(mu_s)
    mu_b = np.asanyarray(mu_b)

    mu_s = np.where(mu_s <= truncation_value, truncation_value, mu_s)
    mu_b = np.where(mu_b <= truncation_value, truncation_value, mu_b)

    mu_on = mu_s + mu_b

    nbins_lon = n_on.shape[-1]
    nbins_lat = n_on.shape[-2]
    nbins_en = n_on.shape[-3]

    truncation_value = np.asanyarray(truncation_value)
    if np.any(truncation_value) <= 0:
        raise ValueError("Cash statistic truncation value must be positive.")

    mu_on = np.where(mu_on <= truncation_value, truncation_value, mu_on)

    stat = np.zeros_like(mu_on, dtype=float)
    
    with np.errstate(divide="ignore"):
        log_mu_s = np.log(mu_s)
        log_mu_b = np.log(mu_b)

    mask_nonzero = n_on > 0

    mask_s0_bgt0 = mask_nonzero & (mu_s == 0) & (mu_b > 0)
    mask_sgt0_b0 = mask_nonzero & (mu_s > 0) & (mu_b == 0)
    mask_both0   = mask_nonzero & (mu_s == 0) & (mu_b == 0)
    mask_general = mask_nonzero & (mu_s > 0) & (mu_b > 0)


    # stat computation
    
    stat[mask_s0_bgt0] = 2*(mu_on[mask_s0_bgt0]	- (np.array([logcomb[i][j][k][0] for i, j, k in zip(*np.where(mask_s0_bgt0))]) + n_on[mask_s0_bgt0]*log_mu_b[mask_s0_bgt0]))

    stat[mask_sgt0_b0] = 2*(mu_on[mask_sgt0_b0] - (np.array([logcomb[i][j][k][-1] for i, j, k in zip(*np.where(mask_sgt0_b0))]) + n_on[mask_sgt0_b0]*log_mu_s[mask_sgt0_b0]))
    
    stat[mask_both0] = np.inf

    idxs = np.argwhere(mask_general)

    for i, j, k in idxs:
        non = int(n_on[i, j, k])

        ns = np.arange(non + 1)

        xn = logcomb[i][j][k] + ns*log_mu_s[i, j, k] + (non - ns)*log_mu_b[i, j, k]

        log_term = log_sum_P_sN_mod(xn)

        stat[i, j, k] = 2 * (mu_on[i, j, k] - log_term)

    # n_on == 0 case
    stat[~mask_nonzero] = 2 * mu_on[~mask_nonzero]

    return stat
    

class BASiL3DFitStatistic(FitStatistic):
    """Cash statistic class for Poisson with known background."""

    @classmethod
    def stat_sum_dataset(cls, dataset):
        mask = dataset.mask
        counts, npred_s, npred_b = dataset.counts.data.astype(float), dataset.npred_signal().data.astype(float), dataset.npred_background().data.astype(float)

        comb_f = dataset.comb_flat
        comb_f = np.ascontiguousarray(comb_f, dtype=np.float64)
        
        if mask is not None:
            mask = mask.data.astype("bool")
            counts = counts[mask]
            npred_s = npred_s[mask]
            # Replace negative values
            npred_s[npred_s < 0] = 0
            npred_b = npred_b[mask]            
            
            npred_s = np.ascontiguousarray(npred_s, dtype=np.float64)
            npred_b = np.ascontiguousarray(npred_b, dtype=np.float64)
            counts = np.ascontiguousarray(counts, dtype=np.long)
            basil_sum = basil_logsum_cython(counts, npred_s, npred_b, comb_f)
        else:
             basil_sum = basil_logsum_cython(counts.ravel(), npred_s.ravel(), npred_b.ravel(), comb_f)
             
        return basil_sum

    @classmethod
    def stat_array_dataset(cls, dataset):
        counts, npred_sig, npred_bkg = dataset.counts.data, dataset.npred_signal().data, dataset.npred_background().data
        return BASiL_3D_logsum(n_on=counts, mu_s=npred_sig, mu_b=npred_bkg, logcomb=dataset.comb)

