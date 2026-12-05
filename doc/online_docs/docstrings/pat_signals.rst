====================
PAT signals
====================

One number per spectrum that follows the dissolved solute, from the spectra
read by ``PharmaPy.PATReaders``. ``band_height`` is for a solute with a band the
solvent leaves free; peak and anchors belong to the compound and solvent (the
values below are those used for caffeine in water)::

    from PharmaPy import PATReaders, PATSignals

    ir = PATReaders.read_ic_spectra("run.iCIR")
    height = PATSignals.band_height(ir.wavenumber, ir.absorbance, peak=1700.0, baseline=(1760.0, 1720.0))

``band_candidates`` proposes peak and anchors from spectra of known states: one
with less solute dissolved (the solvent alone or a slurry), one with more (the
whole charge dissolved), and a stretch where nothing changes, which gives the
noise::

    candidates = PATSignals.band_candidates(
        ir.wavenumber, solvent_spectrum, dissolved_spectrum, steady=slurry_spectra,
        clear_solution=clear_spectra, temperature=clear_temperature,   # optional: the temperature effect
        window=(900.0, 1900.0))                                        # [cm-1]
    first = candidates[0]
    first.peak, first.baseline, first.signal_to_noise, first.per_kelvin

The list is ranked by the step of the band height between the two states over
its noise. It is a proposal to look at, not a decision: it knows only the
spectra it was given. On the caffeine and OABA runs of the examples its first
entry is the band that had been chosen by eye.

``SpectralScore`` uses the whole spectrum, for a solute without such a band. It
is fitted on a reference run, given as three selections of its spectra (boolean
masks, one entry per spectrum), and then applied to any run of the same solute,
solvent and probe::

    fitted = PATSignals.SpectralScore.fit(
        ir.wavenumber, ir.absorbance, temperature,           # [cm-1], [-], [K] of each spectrum
        clear_solution=clear, dissolved=dissolved, slurry=slurry,
        reference_temperature=310.15, window=(900.0, 1800.0), maximum_absorbance=1.3)
    terms = fitted.score(ir.wavenumber, ir.absorbance, temperature, dissolved=dissolved)
    terms.score                                              # 0: dissolved charge, -1: reference slurry

The score needs the liquid temperature of every spectrum, which the spectrum
file does not hold. The temperature effect is taken as linear at every spectral
point and is fitted on the clear-solution spectra: ``temperature_range`` gives
the temperatures they cover, and ``score_per_kelvin`` sizes the part of a score
that rests on extrapolating beyond them. Neither signal is a concentration; a
calibration against known compositions gives one.

From the chord-length counts of ``PATReaders.read_ic_fbrm``, the module gives
the statistics the instrument software reports: counts per chord-length band
and the weighted mean chord on the 100-channel logarithmic grid::

    fbrm = PATReaders.read_ic_fbrm("run.icFbrm")
    bands = PATSignals.chord_band_counts(fbrm.counts, fbrm.channel_edges, [1.0, 10.0, 100.0, 1000.0])  # [um]
    grid = PATSignals.log_channel_edges()                                    # [um] 1 to 1000 um
    mean = PATSignals.weighted_mean_chord(
        PATSignals.chord_band_counts(fbrm.counts, fbrm.channel_edges, grid),
        PATSignals.geometric_midpoints(grid))                                # [um] square weighted

A chord length is not a crystal size, so these follow events in the slurry
and do not measure a size distribution.

``examples/pat/spectrum_to_signal.ipynb`` explains both signals figure by
figure, and ``examples/pat/oaba/ir_signals.ipynb`` goes from the files of one
run to both signals.

.. automodule:: PharmaPy.PATSignals
    :members:
