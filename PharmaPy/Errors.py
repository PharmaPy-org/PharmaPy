# -*- coding: utf-8 -*-
"""
Created on Mon Jun 13 11:14:31 2022

@author: dcasasor
"""


class PharmaPyValueError(ValueError):
    pass


class PharmaPyNonImplementedError(NotImplementedError):
    pass


class PharmaPySpecificationError(AttributeError):
    pass


class PharmaPyTypeError(TypeError):
    pass


class InventoryTrialError(RuntimeError):
    """Request a new numerical trial when a negative inventory is consumed.

    This describes an inadmissible internal evaluation, not a physically empty
    pool. Assimulo callbacks translate it to the backend's explicit recoverable
    error. Outside an active solver callback it remains an ordinary exception.
    Neither the inventory nor its source rate is modified.
    """

