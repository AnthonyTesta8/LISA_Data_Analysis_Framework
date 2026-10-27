# Local NPC source by Nazeela Aimen

The `npc/` package is copied from
[Nazeela Aimen's NPC repository](https://github.com/NazeelaAimen/npc).
The tutorial imports this local package by adding `Software/` to the Python
search path. It does not install or download NPC from GitHub.

All 13 runtime Python files are included. Twelve are byte-identical to the
supplied files. In `npc/logSplines/utils.py`, exactly two return statements have
been adapted for the shared environment's NumPy 2.4:

```python
return phi_value.item()
return delta_value.item()
```

Aimen's Gamma calls still draw arrays of size one. `.item()` returns the
single sampled value as a scalar so that assignment into `phi[ind]` and
`delta[ind]` works. This changes no random draws, equations, prior parameters,
proposal steps, spline construction, or likelihood calculations. The original
scikit-fda implementation remains in use; there is no alternate spline backend.

`sources.json` records SHA-256 hashes of both the original and copied files.
`README.md.upstream` and `pyproject.toml.upstream` retain Aimen's supplied
project metadata for reference. The latter records the original installation
specification; the Framework Project shared requirements provide the compatible
runtime environment used by these notebooks.

The supplied snapshot contains no license file or license declaration. No new
license is assigned to this upstream code.

The scientific method is described by Nazeela Aimen, Patricio Maturana-Russel,
Avi Vajpeyi, Nelson Christensen and Renate Meyer in
[Bayesian power spectral density estimation for LISA noise based on penalized
splines with a parametric boost](https://arxiv.org/abs/2510.00533v3).
The tutorial uses the [LISA periodogram data released by Aimen et al.](https://doi.org/10.5281/zenodo.17169792).
