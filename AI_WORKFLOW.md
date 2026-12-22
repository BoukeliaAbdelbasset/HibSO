# AI-Assisted Workflow & Verification Audit Log

In accordance with Nature Portfolio transparency policies, this document records the role of AI-assisted tools during software engineering, verification, and manuscript production for **HiBSO**.

## Tools Used
- **Google Gemini / Antigravity** (coding, statistical auditing, unit-test authoring, LaTeX production, and prose editing).

## Scope of Assistance
1. **Software engineering & packaging:** Refactoring the core `hibso` package, adding strict boundary/finiteness assertions, migrating from legacy `dasso` module naming, and constructing pinned `environment.yml` / `pyproject.toml` / `r_requirements.txt`.
2. **Statistical & numerical verification:** Authoring automated tests for strict convexity, uniform random-tie-break normal scores, $O(N)$ anisotropic RFF-GP noise-scale matching, and KKT Schur-complement iterative refinement.
3. **Reproducibility & fact verification:** Building `results_registry/metrics_registry.json` (55 SHA256-verified inputs), `manifests/external_validation_manifest.csv` (13 public files), `scripts/verify_facts.py`, and bibliography checks against Crossref/DOI/GEO/Zenodo records.
4. **Scientific editing:** Stylometric and clarity checks to remove formulaic phrasing while preserving 100% of numbers, equations, statistical outcomes, citations, and limitations.

## Human Responsibility & Verification
All mathematical formulations, executed outputs, statistical tests, generated figures, and primary bibliographic citations were programmatically verified against raw execution logs and checksummed registries. Human authors retain full responsibility for scientific accuracy and integrity.

