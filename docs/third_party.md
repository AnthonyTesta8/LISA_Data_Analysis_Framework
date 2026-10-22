# Third-party source and redistribution

Four exact simulator package directories are bundled beneath
`lisa_pspline/instrument_noise/_vendor/`:

| Package | Retained release |
| --- | --- |
| lisaconstants | 2.0.2 |
| lisaorbits | 3.0.0 |
| lisainstrument | 1.7.1 |
| pytdi | 2.2.1 |

They originate in the project's previously retained `LISA SGWB Dataset/Software/`
releases. The numerical source is copied without physics changes; original
licence and attribution files accompany the vendored packages. Standard runtime
dependencies listed in `pyproject.toml` are installed normally. Generation loads
the retained versions lazily; spline analysis does not initialize the simulator.

The P-spline sampler is retained at `Splines/npc/src/npc/`, previously under
`Github_Code/npc/`. Its mathematics are unchanged. Historical source metadata is
preserved locally at `archive/upstream_npc_git/`; it is not a runtime dependency
and is excluded from the repository.

A licence declaration for the local `npc` source has not been identified. This
project makes no new grant of rights to that source. Verify upstream permission
before public distribution, and retain any notices established during that
verification. A repository's private visibility does not waive third-party
licence obligations. An umbrella project licence must not claim rights over
third-party software that the project does not possess.
