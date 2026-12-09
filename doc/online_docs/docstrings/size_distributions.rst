====================
Size distributions
====================

Crystal size distributions between a sizing instrument and a population
balance. An instrument reports the share of the crystal volume in each size
class; a population balance starts from moments or from a number density on a
size grid. Sizes are in micrometers.

A seed is described by its crystal volume, the seed mass over the crystal
density, and by how that volume is spread over size. For the method of
moments::

    from PharmaPy import SizeDistributions

    crystal_volume = seed_mass / crystal_density / slurry_volume    # [m3/m3 slurry]
    # measured: volume share of each instrument class
    moments = SizeDistributions.moments_from_volume(
        class_size, volume_percent, crystal_volume, shape_factor)   # [um], any unit, [-]
    # all crystals of one size
    moments = SizeDistributions.moments_from_volume([seed_size], [1.0], crystal_volume, shape_factor)
    # lognormal volume distribution
    moments = SizeDistributions.lognormal_moments(median, geometric_deviation, crystal_volume, shape_factor)

The result is ``moments_init`` of ``MomentsPopulationBalance``. For
``OneDFVMMechanism`` the measured volume is first moved to the cells of the
size grid::

    faces = SizeDistributions.cell_faces(x_grid)                    # [um]
    shares = SizeDistributions.rebin_volume(
        volume_percent, SizeDistributions.cell_faces(class_size), faces)
    distrib_init = SizeDistributions.number_density_from_volume(
        x_grid, shares, crystal_volume, shape_factor)               # [#/(um m3 slurry)]

In the other direction, the size distribution an instrument would report is
predicted from a result on the size grid::

    predicted = SizeDistributions.volume_fractions_in_classes(
        x_grid, result.distrib_solid0, SizeDistributions.cell_faces(class_size))

Every crystal of a cell is counted at the size of its node, as
``OneDFVMMechanism`` does, so the crystal mass is exact and the number of
crystals is as good as the cells are narrow. Mean sizes and the other
predictions come from ``PharmaPy.SlurryMeasurements`` with
``state_from_number_density``.

.. automodule:: PharmaPy.SizeDistributions
    :members:
