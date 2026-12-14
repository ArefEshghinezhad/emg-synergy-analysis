# RunnerWPT 2.0.0

**Aref Eshghinezhad** · [Cite this software](CITATION.cff)

RunnerWPT compares dominant-leg surface EMG before and after fatigue in runners. It estimates muscle synergies from the broadband signal and four wavelet packets using nonnegative matrix factorization (NMF). Each runner contributes one pair to the group analysis. Multiple running cycles are repeated observations within that pair.

[Study configuration](study.json) · [Persian guide](START_FA.html) · [Citation metadata](CITATION.cff) · [Methods](#signal-processing)

**Study data stay local.** The repository contains code, settings, documentation and synthetic tests. It excludes recordings, study results and participant identifiers. Keep the input workbooks, pairing lists, run logs, figures and results outside the checkout. Open the downloaded `START_FA.html` in a browser for the Persian guide.

## Run the tests

Use Python 3.10 or later. The test environment uses 64-bit Python 3.12 on Linux. Run the following commands from the repository root. The unit tests use synthetic signals and temporary fixtures.

```sh
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# On Windows PowerShell, replace python below with .\.venv\Scripts\python.exe
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The optional [pinned dependencies](requirements-tested.txt) describe the Linux test environment. To reproduce an individual study run, consult the package versions and Python version recorded in that run's private `run.json`.

### Try a complete run without study data

The optional [demo generator](examples/make_demo.py) creates four workbooks for two synthetic runners, with three cycles per workbook. Choose a new directory, separate from any research inputs. The generator refuses to overwrite an existing folder.

```sh
python examples/make_demo.py "../synthetic"
python run.py check "../synthetic" --out "../test-output"
python run.py study "../synthetic" --jobs 2 --sensitivity --out "../test-output"
```

A warning about two pairs versus the planned thirty is expected. The demo checks file handling, model fitting and report generation. Its results have no physiological interpretation.

## Analyze a paired study

Choose **2** in `python start.py` to check your folder, then **4** to run the paired analysis with sensitivity checks. The equivalent command-line workflow assumes your private `Data` directory is a sibling of the repository. Adjust the paths to your own files.

```sh
python run.py check "../Data" --out "../results"
python run.py study "../Data" --jobs 2 --sensitivity --out "../results"
```

The first command checks pairing and cycle quality. Review `pairs_audit.csv` and `cycle_audit.csv` before fitting models. Each invocation creates a separate timestamped folder. The paired run generates a local `report.html`, CSV tables, NumPy arrays and figures. Open `run.json` first to check the status, warnings and any failed sensitivity settings.

For a single descriptive example with your own workbook use `python run.py sample "../Data/R01/Post.xlsx" --condition Post --out "../results"`.

### Channel order

The input workbook uses eight columns. The [configuration](study.json) supplies the display names at runtime. Leave the Excel headers unchanged.

| Excel | Label | Muscle |
| --- | --- | --- |
| m1 | TA | Tibialis anterior |
| m2 | PL | Peroneus longus |
| m3 | EDL | Extensor digitorum longus |
| m4 | SOL | Soleus |
| m5 | MG | Gastrocnemius, medial head |
| m6 | LG | Gastrocnemius, lateral head |
| m7 | BF | Biceps femoris |
| m8 | VL | Vastus lateralis |

### Cite and verify this version

> Eshghinezhad, A. *RunnerWPT for paired wavelet packet and muscle synergy analysis of running EMG* (Version 2.0.0) [Computer software].

Cite the version-specific DOI if one has been assigned. Otherwise, add the publication year and a permanent GitHub link to the exact commit used for analysis. Run `git rev-parse HEAD` in the checkout to obtain that identifier. Retain the original `run.json` privately as it contains study IDs and file hashes.

```sh
python verify_run.py "../results/study_YYYYMMDD_HHMMSS_ffffff/run.json"
```

Substitute the actual run folder. The verifier compares the SHA-256 hashes of `run.py` and the `runnerwpt` modules, the software version and the effective configuration with this checkout. It accepts Windows and POSIX path separators. Intentional command-line overrides will appear as configuration differences. A match alone cannot establish data quality, identical runtime dependencies or successful completion of every analysis.

### Launchers

`python start.py` provides a simple picker. Use `python start.py --text` to enter a path. On Windows the optional `Start_Windows.bat` creates a local virtual environment and installs missing packages on the first run. No EMG data are transmitted. Subsequent analyses run locally. The program never edits input workbooks. Use the explicit command line for protocol overrides and manifests. Use one worker on a memory-limited system. If interrupted, restart in a new result directory. The JSON status must indicate completion before extracting results.

### Data contract

* Each recording is a single XLSX workbook. One worksheet is one running cycle, signed EMG samples down rows, headers m1 through m8. Keep only these channels. Use a consistent acquisition gain, filter chain, side, visit definition, electrode sites, units, and event boundaries across visits.
* Sampling is 2,000 Hz by default. Do not use rectified, averaged, enveloped or time-warped exports. The unit is intentionally unspecified. Inspect the acquisition metadata and edit the `units`, `input_note`, `muscle_names` and `plot_labels` fields where necessary. Use `Config.read(path_to_study_json)` in Python to apply the study-specific EDL mapping. The generic `Config()` fallback keeps the broad original channel label.
* Default layout is `Data/R01/Pre.xlsx` and `Data/R01/Post.xlsx` through R30. An alternative is `Data/Pre/R01.xlsx` and `Data/Post/R01.xlsx`. Automatic discovery considers files exactly one directory below Data. An explicit UTF-8 comma-delimited `--pairs pairs.csv` with headers `id,pre,post` uses only the listed pairs. The paths are relative to Data. Use anonymized IDs, preferably with a letter prefix to preserve leading zeros.
* For manual exclusions supply `--exclude exclusions.csv` with `id,condition,sheet,reason` and a documented reason for each excluded sheet. Use exact IDs and titles, including case, with Pre or Post. The ID in single-file mode is Example. An unmatched condition stops the program unless `--allow-incomplete` is explicit. Review pairs_audit.csv against the roster, including runners missing both files. The expected count of 30 is checked in study mode.
* Only for verified dominant-foot contact to the next such contact, add `--events events.csv` with `id,condition,sheet,toe_off_sample` for every non-manually-excluded sheet. The first EMG sample is 1 (row 2 in Excel). Toe-off must be internal to the cycle. The phase summaries interpolate the normalized C profile at the measured event. There is no default stance duration or inferred event.
* For a different protocol use a copy of `study.json` with `--config`. The command line has priority over that file. `--condition Pre` sets a single-file label explicitly. The default label is Post except for a workbook named Pre.xlsx. `--equalize-cycles` uses the first min(nPre,nPost) eligible sheets per pair in workbook order. Use as a prespecified sensitivity analysis if order has a defensible meaning.

## Signal processing

Each cycle is demeaned per channel. The input may have been filtered at 20–450 Hz. As this is unverified, there is no additional digital filtering by default. `--notch-hz 50` or 60 applies a Q=30 IIR notch, followed by an optional `--bandpass-hz 20 450` Butterworth (prototype order 2, band-pass order 4 per pass). Both use zero-phase forward and reverse filtering of each available segment. Prefer documented filtering of continuous acquisitions before segmentation when available. Further filtering of an already filtered signal changes its transfer function.

For each channel, a decimated orthogonal db4 wavelet packet tree at level 4 yields 16 nominal bands of width 2000 / 2^(4+1) = 62.5 Hz. The implementation uses PyWavelets frequency order. The first four reconstructed leaves are aaaa, aaad, aadd and aada. Each is reconstructed at the original sampling rate. The guard on each side is (wavelet filter length − 1) × (2^level − 1) + half the centered RMS span = 155 samples for the defaults. Reflective extensions include any offset on the left and extra samples on the right to reach a multiple of 16. The transform uses periodization on this extended domain. Guard regions are discarded after the centered RMS operation. Boundary estimates can still depend on the finite segment and its extension.

The four analysis filters overlap. The theoretical energy response in packet_response.csv is the product of squared filter gains at successively doubled frequencies, divided by 2 per stage. It is checked against the partition of unity over all leaves. The first four packets need not account for all EMG energy. Broadband means the entire available preprocessed signal. Single-packet mean squares are computed over the retained samples. Do not add them to estimate full-signal variance on the cropped interval.

RMS is the square root of the centered mean square over 101 native samples, including both endpoints 25 ms from the center. Squaring already removes polarity. Separate rectification before wavelet decomposition would alter frequency content. Each cycle is linearly interpolated on 101 phase points. The divisor per muscle and runner is the largest native-time broadband RMS across all retained cycles in the two visits, or across the only workbook in sample mode. The same divisor scales all representations. The optional shared_p95 divisor is computed from the pooled phase-normalized broadband envelopes. Independent single-file exports must never be combined to estimate paired changes.

Spectral QC uses Welch power density with a Hann window of 250 ms (or a shorter whole segment), 50% overlap, constant detrending and NFFT equal to the sampling rate. Zero padding produces a 1 Hz grid, which does not imply 1 Hz independent spectral resolution. MNF and MDF summarize 20–450 Hz via trapezoidal integration. Line contrasts compare integrated power within ±2 Hz of 50 or 60 Hz with the mean of equal-width windows centered 10 Hz to either side. Review raw signals and spectra for artifacts. High channel correlation above 0.95 in absolute value, any absolute peak over 12 standard deviations after centering, or a repeated extreme at least max(5, 0.5% of sample count) are review flags. Duplicate numeric cycles and identical or polarity-inverted channel copies are rejected.

## Factorization and inference

The manuscript convention is V ≈ WC with V of shape 8 × (101R) for R cycles. Each runner, condition and representation is fitted separately. Internally scikit-learn factors the transpose. The exported weights have unit L2 column norms. Coefficients are rescaled so that reconstruction is invariant. Rank one is the nonnegative leading singular pair. Ranks 2–7 use the coordinate descent solver with the Frobenius objective, seed 14287, 20 starts at each optimized rank, tolerance 0.0001 and 3,000 iterations. Starts that hit the limit or yield inactive factors are rejected. The smallest residual sum of squares among the valid starts wins. Rank 8 is the exact identity ceiling. Watch for nonmonotone fits or few converged starts. Recheck optimization without selecting parameters by significance.

Uncentered VAF = 100 × (1 − squared residual norm / squared input norm). The same formula is applied per muscle. The primary proposed count is the smallest global VAF ≥90% rank. Also recorded are k90 with every local VAF ≥75%, k95 and the smallest k with VAF ≥95% and a nonnegative next increment below one percentage point. Missing successors never count as zero improvement. The optional rule can be undefined.

For structural comparisons, each band uses the smallest rank 1–7 reaching both global 90% and all-channel 75% in at least 90% of pooled recordings. The procedure is invariant to swapping conditions. It is an analyst-defined rule to check against the scientific hypothesis. A failed band retains the count analysis but has no common-rank factor estimates. The optional mode uses the smallest tied mode of individual counts. A manual comparison rank never redefines individual k90.

Cosine similarity of unit weight columns drives optimal one-to-one assignment within each pair. Paired normalized averages are iteratively assigned to a medoid-initialized group template. Labels are sorted by grand peak phase only within each band. Inspect pair cosine, cosine to the mean of other already aligned runners, the total-similarity loss on forbidding a selected link, stability across random starts and cycle omission. The 0.80 cosine and 0.05 assignment gap are diagnostic thresholds. Low values are warnings, with no automatic pruning. Matching maximizes observed similarity and can mask changes or force imperfect correspondences. A common rank can split or combine factors. Both W and C inference are conditional on the chosen rank and alignment.

For the fixed-rank omission diagnostic, each cycle is withheld in turn, the remaining cycles are refitted with three starts at optimized ranks, and the omitted cycle is projected with nonnegative least squares. Rank and scale stay fixed. This is an internal stability diagnostic. With `--sensitivity`, individual k90 is also re-estimated on each retained subset using the original reference and full start schedule. Other one-at-a-time variants change the RMS span to 30 or 70 ms, the reference to shared_p95, the wavelet to sym8, the decimation origin by half a packet period, the optional band-pass to 20–450 or 20–400 Hz, or the optional notch to 50 Hz. These reruns assess k90 only.

Cycle-averaged C supplies mean activation by trapezoidal area divided by 100, peak amplitude, and total duration strictly above half peak with linearly interpolated crossings. Peak phase, circular center and resultant length are descriptive. Multiple bursts may have a poorly defined center. A W above 0.30 is a visual cue. Neither W nor C is percent MVC. Do not infer motor-unit types, neural commands or a causal fatigue effect from these decompositions alone.

All inferential differences are Post minus Pre with one pair per runner. The four packet k90 contrasts use exact two-sided within-runner sign flips of integer differences, with absolute mean as statistic. The distribution is computed by counting all attainable signed sums. Holm adjusts the four p-values. Independence of runners and symmetric, sign-exchangeable null differences are assumed. A separate two-sided binomial sign test ignores zero differences and uses its own Holm adjustment. It targets the direction among nonzero changes. Zeros are retained in the primary estimates. The paired standardized effect is mean difference / sample SD of differences, undefined at zero SD. The 95% percentile intervals are marginal, based on 10,000 resamples of complete pairs. With highly discrete counts report raw change frequencies as well.

A single exploratory family covers broadband k90, six contrasts comparing the k90 changes between packets, all matched weights, three activation summaries and each of the 101 activation points. The statistic is the absolute signed sum divided by the Euclidean norm of the difference vector, with a zero vector assigned zero. The same runner sign is used across all variables. Each statistic is compared to the maximum across the family. Up to 15 pairs the program enumerates every sign pattern. For more pairs it defaults to 19,999 random draws with a plus-one numerator and denominator correction. The maximum-statistic procedure assumes joint sign symmetry under the relevant null and subset pivotality for strong familywise control. Treat the results as exploratory. A fixed pre/post order without an unfatigued control cannot separate fatigue from practice, time or other period effects.

## Numeric exports

Use CSV files in UTF-8 with BOM. Blank indicates undefined or inapplicable. Import anonymized ID fields as text. See START_FA.html for the file map. Values in activation_C.csv are mean profiles per runner and visit. The following code reads cycle-level results from a completed output folder.

```python
import csv
from pathlib import Path
import numpy as np

root = Path("../results/study_YYYYMMDD_HHMMSS_ffffff")  # replace with a completed run directory
with (root / "array_index.csv").open(encoding="utf-8-sig") as stream:
    index = list(csv.DictReader(stream))
with np.load(root / index[0]["file"], allow_pickle=False) as arrays:
    band = "B1"
    ix = arrays["bands"].tolist().index(band)
    X = arrays["normalized_rms"][:, ix]  # R x 101 x 8
    W = arrays[band + "_individual_W"]  # 8 x individual k90, original order
    C = arrays[band + "_individual_C"]  # R x 101 x individual k90
    estimate = C @ W.T
    vaf = 100 * (1 - np.sum((X - estimate) ** 2) / np.sum(X**2))
    print(index[0]["condition"], band, W.shape[1], round(vaf, 2))
    if band + "_W" in arrays:
        W_matched = arrays[band + "_W"]  # aligned common-rank factors
        C_matched = arrays[band + "_C"]
```

Inspect run.json and cycle_audit.csv first. The program reports descriptive values only for a single workbook or one complete pair. Precision can vary slightly with the math library, package versions and hardware. Report the protocol actually run, including rejected data and any departures from the defaults.

## Methodological references

- [Hu et al. (2025), *Enhancing Jump Performance Through Blood Flow Restriction Squat Exercise: A Muscle Synergy Analysis Using Wavelet Packet Transformation*](https://doi.org/10.52082/jssm.2025.578). This study motivated the four nominal frequency bands and 90% reconstruction criterion.
- [Xie et al. (2022), *Estimation of Time-Frequency Muscle Synergy in Wrist Movements*](https://doi.org/10.3390/e24050707). This study motivated the additional 95% reconstruction and incremental-gain criterion.

The paired running design, preprocessing, common-rank selection, matching and inference are implementation choices for this application. Document the settings actually used when reporting results.
