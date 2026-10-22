# Units, selection and data integrity

Mojito TDI streams such as `tdis/X2` are carrier beatnote frequency fluctuations
in Hz. Generated LISAInstrument/pytdi channels use the same native convention in
this reproduction. A density spectrum of samples in Hz has units Hz²/Hz:

```
PSD unit = sample unit squared / frequency unit = Hz²/Hz
```

The label correction from historical Hz⁻¹ labels does not change the samples,
periodograms, transfer-model values or cached posterior summaries. Hz⁻¹ applies
to dimensionless fractional-frequency samples, which require an explicitly
requested division by a laser frequency. Do not infer a normalization from a
plot label.

`MojitoDataset` opens HDF5 files read-only. Inspection reports group names,
dataset shapes, dtypes and attributes without materializing the TDI arrays.
Native `read` returns selected stored values without scaling, detrending,
interpolation or resampling. Unit attributes are reported if present; otherwise
the documented Mojito native-Hz convention is recorded as the source.

The selection interval defaults to `[start, stop)`. Elapsed seconds are relative
to the file's first stored sample. Absolute seconds use the file's sampling time
system. Sample bounds are indices. A coalescence-relative request requires an
absolute coalescence time supplied by the caller. The loader selects existing
samples inside bounds; it does not interpolate boundaries or clip requests
silently. Returned segment time starts at zero, and original timestamps remain
available through provenance and `absolute_time`.

Native stacking requires compatible grids and units before summation. Original
files are never edited. Cross-dataset injection can pair distinct elapsed source
and noise intervals. Requested amplitude scaling, unit conversion or resampling
must be explicit, is reported by the API, and appears in result metadata.

Mojito's `noise_estimates/XYZ` can contain time-dependent covariance estimates.
The X-channel diagonal is an estimated PSD reference, not a guaranteed true
spectrum. Before comparing it with a blocked periodogram, reconcile channel
basis, units, frequency grid and time coverage. The inspector does not silently
average, interpolate or adopt those estimates as truth.

Sources: [ESA Mojito reader documentation](https://mojito-e66317.io.esa.int/content/drinking/reader.html)
and the locally retained LISAInstrument/pytdi source releases.
