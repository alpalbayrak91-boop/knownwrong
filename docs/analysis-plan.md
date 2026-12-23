# Pre-Registered Statistical Analysis Plan — knownwrong Human Audit (Catalyst v10k)

> **STATUS: PRE-REGISTERED BEFORE ANY HUMAN DATA COLLECTION.** Frozen prior to announcing the April 2027 public audit seed. Frozen publicly prior to announcing the April 2027 audit seed.

## 1. Target Universe and Estimands (`U_cov` vs. `U_all`)

Let `U_all` denote all `N_all = 325` advisories across the nine scientific Python packages in the frozen April 2027 `knownwrong` release (`b276e41` baseline). Because a package enters the human audit only if at least two selected reviewers achieve `Tier 2` or `Tier 3` verified competence (verified from public code/PR/paper evidence), we explicitly separate two universes:

1. **Covered Universe (`U_cov` subset of `U_all`):** All `N_cov = sum_{p in U_cov} N_p` advisories belonging to packages with `deg(pkg) >= 2` qualified reviewers. **All primary point estimates and confidence intervals refer strictly to `U_cov`.** We never silently extrapolate `U_cov` rates to excluded packages.
2. **Out-of-Scope Packages (`U_excl = U_all \ U_cov`):** Any package failing `deg(pkg) >= 2` (count `N_excl = N_all - N_cov`) is reported in a dedicated out-of-scope table. To preserve transparency for the full 325-entry database, we report non-parametric **Manski worst-case bounds** over `U_all` by plugging in `0%` and `100%` for unobserved excluded entries:
   - Lower bound: `p_all_low = (N_cov / N_all) * p_cov`
   - Upper bound: `p_all_high = (N_cov / N_all) * p_cov + (N_excl / N_all)`

## 2. Primary and Secondary Outcomes

### Primary Outcomes (Main Double-Blind Audit: `n = 60`, or `n = 48` under Pilot Stop-Rule)
1. **Population-Weighted Verdict Rates over `U_cov` (`accept`, `fix`, `reject`):**
   Because Hamilton proportional stratified sampling with floor `>= 1` per package oversamples small strata (e.g., `networkx` gets `1/60 = 1.67%` of the sample vs. `2/325 = 0.62%` of the population — a `2.71x` oversampling factor), an unweighted sample mean is biased whenever defect rates vary by package. We therefore compute **Horvitz-Thompson / stratified population-weighted rates**:
   - Point estimate: `p_cov = sum_{p in U_cov} w_p * p_p`, where `w_p = N_p / N_cov` and `p_p = k_p / n_p`.
   - Finite-population-corrected (FPC) variance: `Var(p_cov) = sum_{p in U_cov} w_p^2 * (1 - n_p / N_p) * v_p`, where:
     - For `n_p >= 2`: `v_p = p_p * (1 - p_p) / (n_p - 1)` (unbiased within-stratum sample variance).
     - **Singleton stratum rule (`n_p = 1`, e.g., `networkx` with `N_p = 2, n_p = 1`):** Since `n_p - 1 = 0` makes sample variance undefined, we substitute the **conservative binomial upper bound** `v_p = 0.25` (maximum Bernoulli variance) multiplied by FPC `(1 - 1 / N_p)`. For `networkx` (`w_p = 2/325`), this adds `(2/325)^2 * 0.5 * 0.25 = 4.7e-6`, avoiding division-by-zero without understating uncertainty.
   - Confidence interval: 95% normal/FPC interval clamped to `[0, 1]` reported alongside a 5,000-draw stratified bootstrap 95% CI.
2. **Human-Human Inter-Rater Agreement (Raw Pre-Adjudication Blind Sheets):**
   Computed strictly on raw, unmodified Stage-1 blind sheets (never post-adjudication): full 3x3 confusion matrix, raw agreement %, unweighted Cohen kappa, linear-weighted Cohen kappa (`accept=0, fix=1, reject=2`), and nominal & ordinal Krippendorff alpha with stratified bootstrap 95% CIs.

### Secondary Outcomes
1. **AI-Human Agreement:** On the intersection of the human sample with `audits/2026-12-23-a.csv` and `audits/2026-12-23-b.csv`, report 3x3 confusion matrices, raw agreement, unweighted/linear-weighted Cohen kappa, nominal Krippendorff alpha, and per-question failure rates (Q1-Q5).
2. **Post-Repair Second Look (`n = 15` to `20` fresh single-reader entries):** Descriptive `accept`/`fix`/`reject` counts and Wilson 95% CIs, explicitly tagged as single-reader (not double-blind) and strictly disjoint from the main 60-entry sample.
3. **Reviewer Time & Cost Calibration:** Median, IQR, and per-package `minutes_spent` across all submitted sheets.

## 3. Small-Package Uncertainty Reporting

For any package stratum with `n_p <= 5` (in the 60-entry stratified design: `networkx` `n=1`, `numpy` `n=2`, `xarray` `n=2`, `sympy` `n=3`, `scikit-learn` `n=3`, `statsmodels` `n=4`), normal-approximation intervals are invalid and per-package statistical power is low. We pre-specify:
- Report **raw counts (`k / n_p`)** plus **exact Clopper-Pearson (two-sided 95%) confidence intervals** (descriptive only).
- Never claim statistically significant between-package differences for strata with `n_p <= 5`.
- Aggregate cross-package comparisons only along pre-defined domain clusters (`tabular`: `pandas` + `polars` vs. `scientific/numerical`: remaining seven packages).

## 4. Pre-Specified Protocol Branches

### A. Pilot Stop-Rule (`60 -> 48` Transition)
If the May-June paid five-entry joint calibration shows median review time `> 55 minutes`, the main sample steps down from `n = 60` to `n = 48` at `50 USD/entry` (`48 x 2 x 50 = 4,800 USD`) **before** drawing the public seed. Allocation uses the exact same Hamilton proportional floor-1 rule over `U_cov` (`9/9` packages still `>= 1`), and the exact same Horvitz-Thompson estimator applies (worst-case FPC-adjusted 95% CI half-width widens modestly from `+/-11.1%` to `+/-12.7%` at `p = 0.50`).

### B. Missing, Incomplete, or Withdrawn Sheets
Sampled entries are never silently dropped. Every drawn entry receives an explicit disposition (`completed_double`, `completed_single_after_attrition`, `missing_unassigned`). Primary weighted estimates use `completed_double` entries (with within-stratum re-weighting if a backup specialist completes the second read); any entry that remains `missing_unassigned` after exhausting the backup waitlist is carried into a **mandatory Manski non-response sensitivity bound** (setting all missing entries to `0` vs. `1`).

### C. Post-Adjudication Verdict Rules (Primary vs. Sensitivity)
- **Stage-1 raw agreement** always uses unmodified blind sheets.
- **Stage-2 final entry verdict** (for database defect rates and database updates) follows the deterministic 3-class rule:
  1. Exact match (`accept/accept`, `fix/fix`, `reject/reject`) -> direct verdict.
  2. Adjacent split (`accept` vs. `fix`) -> `fix` if reproducible via `knownwrong run ID`, else routed to blind 3rd reader.
  3. Substantive split (`reject` vs. `accept` or `reject` vs. `fix`) -> blind 3rd qualified reader (up to 5 slots from the 20-entry single-reader reserve); if no 3rd reader covers the package or split remains unresolved -> conservative `reject` (withdrawn from database, both raw sheets published).
- **Sensitivity reporting:** We publish both reader-level pre-adjudication rates (2 ratings per entry) and entry-level post-adjudication rates side by side.
