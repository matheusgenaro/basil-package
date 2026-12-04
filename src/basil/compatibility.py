from importlib.metadata import version
from packaging.version import Version

gammapy_version = Version(version("gammapy"))

if Version("1.0") <= gammapy_version <= Version("1.3"):

    from .datasets.datasets_basil import SpectrumDatasetOnOffBASiL
    from .map.map_basil import MapDatasetBASiL

elif gammapy_version >= Version("2.0"):

    from .statistics.register import register_basil

    register_basil()

    from .datasets.datasets_basil_v2 import SpectrumDatasetOnOffBASiL
    from .map.map_basil_v2 import MapDatasetBASiL

else:
    raise ImportError(
        f"Unsupported Gammapy version: {gammapy_version}"
    )

