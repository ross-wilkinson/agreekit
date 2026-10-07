# Source papers

Copies of the papers the methods come from are kept in `raw/papers/`, which is
git-ignored. They are for our own verification and stay untracked until their
copyright position is confirmed. A fresh clone will not contain them.

| File in `raw/papers/` | Citation | Obtained | Used for |
|---|---|---|---|
| `Bland and Altman 1986 - The Lancet.pdf` | Bland JM, Altman DG. Statistical methods for assessing agreement between two methods of clinical measurement. *Lancet* 1986;1(8476):307-310 | Supplied by Ross, 2026-10-06 | The limits of agreement method; its peak-flow data are the worked example in Carkeet 2015 |
| `Bland and Altman 2007 - J Biopharm Stat.pdf` | Bland JM, Altman DG. Agreement between methods of measurement with multiple observations per individual. *J Biopharm Stat* 2007;17(4):571-582 | Supplied by Ross, 2026-10-06 | `variance_components` and the repeated-measures limits of agreement; worked example in `tests/test_published_examples.py` |
| `Carkeet 2015 - Optom Vis Sci.pdf` | Carkeet A. Exact parametric confidence intervals for Bland-Altman limits of agreement. *Optom Vis Sci* 2015;92(3):e71-e80 | Supplied by Ross, 2026-10-06 (as `carkeet2015.pdf`) | `exact_loa_ci`; Table 1 coefficients and worked example in `tests/test_published_examples.py` |

## What checking against them found

- **Carkeet 2015.** `exact_loa_ci` reproduces Table 1 to the four decimals
  printed, and the worked example to within rounding.
- **Bland and Altman 2007.** The method reproduces the paper's residual mean
  square, between-subject variance, total SD, and limits of agreement to six
  or more significant figures, **but only with different subject labels from
  those printed in the paper's Table 1.** In the table's middle column the
  labels for subjects 6, 7, and 8 each begin one row early. As printed, the
  group sizes give a sum of squares of 314 and a residual mean square of
  0.2276; the paper's text states 312 and 0.170714026. Moving those three
  boundaries down one row gives 312 and reproduces every number in the text.
  This was found by searching the contiguous groupings consistent with the
  paper's stated totals; it has not been checked against an erratum or with
  the authors.

## Open copyright questions

- `tests/test_published_examples.py` contains the 60 pairs of values from
  Table 1 of Bland and Altman 2007 and a handful of coefficients from Table 1
  of Carkeet 2015. Both are subscription articles. Confirm that using
  published data as test fixtures, with citation, is acceptable before this
  repository is made public.

## Still cited without a copy

- Zou GY. Confidence interval estimation for the Bland-Altman limits of
  agreement with multiple observations per individual. *Stat Methods Med Res*
  2013. Named in the README as the analytic interval not yet implemented; the
  citation is from memory and unverified.
