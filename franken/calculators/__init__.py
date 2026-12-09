"""Deploy the franken model as a calculator through different interfaces.

Only the ASE calculator is imported eagerly. The other wrappers depend on
optional extras (mace, metatomic/metatrain, torch-sim) and must be imported
from their own modules, e.g. ``franken.calculators.mace_inf_wrap``.
"""

from .ase_calc import FrankenCalculator

__all__ = ("FrankenCalculator",)
