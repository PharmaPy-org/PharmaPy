====================
Solubility
====================

Solubility against temperature in van't Hoff form,
``ln(ratio) = intercept + slope / T``, with the dissolved solute per solvent at
saturation [kg/kg] and the temperature [K]. The two constants are fitted to
saturated compositions, and the curve is valid only over the temperatures of
those points::

    from PharmaPy import Solubility

    intercept, slope, scatter = Solubility.fit_vant_hoff(temperature, ratio)   # [K], [kg/kg]
    Solubility.saturated_ratio(293.15, intercept, slope)                       # [kg/kg] at 20 C
    Solubility.saturation_temperature(0.05, intercept, slope)                  # [K] where 0.05 kg/kg saturates

A crystallizer takes the curve through its kinetics, on the same basis::

    from PharmaPy.Kinetics import CrystKinetics

    kinetics = CrystKinetics(
        solub_fn=lambda temp, conc=None: Solubility.saturated_ratio(temp, intercept, slope),
        solubility_basis="mass_per_mass_solvent", growth=growth, nucl_sec=secondary_nucleation)

``examples/pat/fit_solubility.py`` fits the curve to the points of a described
dataset, one per spectrum taken on a heating ramp while solid is still present.

.. automodule:: PharmaPy.Solubility
    :members:
