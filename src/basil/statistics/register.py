from gammapy.stats import FIT_STATISTICS_REGISTRY

from .fit_statistics import BASiLFitStatistic, BASiL3DFitStatistic

def register_basil():
    FIT_STATISTICS_REGISTRY["basil"] = BASiLFitStatistic
    FIT_STATISTICS_REGISTRY["basil3D"] = BASiL3DFitStatistic

