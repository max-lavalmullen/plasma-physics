# Certified identifiability of ion pressure anisotropy after FPI upper-endpoint removal

Independent AI-assisted mathematical and observational research commissioned by Maximilien Laval-Mullen, building on Guy Laval's published geomagnetic-tail kinetic work. This is a research manuscript, not an externally peer-reviewed publication. The object of study is the **numerical high-energy extrapolation interval of the FPI ion moments**, not an unmeasured physical ion population or a claim about onset or instability.

- [Paper (PDF)](Endpoint_Anisotropy.pdf)
- [LaTeX source (standalone)](Endpoint_Anisotropy.tex)
- Per-record results: [MMS2](results/records-mms2.csv), [MMS3](results/records-mms3.csv), [summary and SHA-256 receipts](results/summary.json), [fractional endpoint results](results/fractional-summary.json), [independent certificate audit](results/certificate-audit-summary.json)
- [Reproducibility source and pinned inputs](replay/), [clean packaged replay receipt](results/clean-replay-receipt.json)

## Findings

A frozen 17-probe/day non-pilot set of 3,897 DIS moment records yielded 3,841 accepted rows. Under the specified shell/ball moment idealization, exact feasible decompositions show both possible retained anisotropy signs in 3,031 rows; exact outer, projected or dual certificates establish a unique sign in 810. The independent certificate audit reconstructs all those signs without trusting a numerical optimizer. For all 810 forced cases, the sign independently reconstructed from the same-version official auxiliary integrands agrees in both the official basis and recorded field-mean basis. Across the accepted records, 186 numerical endpoint deletions flip the anisotropy sign in the official basis, and 123 preserve both signs over the entire recorded field path with fixed tensors. Only six of these preserve both signs with a strictly positive 1% margin, and none at 2% or 5%. The entire fractional-endpoint sensitivity curve is an exact quadratic sign test. These are descriptive clustered records, not independent samples or an estimate of population prevalence.

## Reproduce

From `replay/` on a system with Python 3.12 and public HTTPS access to the NASA MMS LASP Science Data Center:

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python replay.py --groups 3  # independent small clean end-to-end reproduction
python replay.py             # all 17 groups; two fresh pinned modes
```

The full replay requires at least 3 GB of free work-directory space for sequential transient NASA CDF downloads; it verifies exact file SHA-256 and exact archived model-output hashes. It writes intermediate and result JSON files in the `.recovery*` directories beneath the replay project. The directories are part of the reproducible source layout, not external services. Every group has been independently replayed and audited. Group 3 (MMS2 June 22, 2018; 62 records) was also tested from a clean copy of this exact packaging layout, reproducing all auxiliary, path, feasibility, fractional and certificate audit SHA-256 receipts. Python, NumPy, SciPy and cdflib versions used are listed in `requirements.txt`; SciPy optimizer differences across platforms may alter proposal multipliers, so a mismatch must not be silently accepted. The rational certificate checker validates the actual stored certificates without floating optimization. The program does not redistribute raw CDF files or require a private data source. `frozen-spin-fields.json` records the public-derived selection; it is not intended as a fresh representative catalog survey.

The mission data are from the NASA MMS Science Data Center. Acknowledge the MMS FPI, FGM, EDP teams and Hubbert's public catalog, as cited in the paper. The source artifacts and README are provided for reproducibility; no external scientific review is claimed.
