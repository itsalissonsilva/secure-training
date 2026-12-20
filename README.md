# Secure Training Pipeline

In building this MLSecOps pipeline I wanted to be able to trace the classifier used for inference back to the data and code I had used to train it. I assumed that anyone who could replace the file containing the model could also replace a checksum saved in the same directory, so I had the release process repeat the fit from the training code and data it already had. The only file it needs from the trainer is the candidate model.

![Training passes a candidate to the release process, which repeats the fit and signs a manifest. Inference checks the release against a public key and an approved digest.](figures/secure-training-overview.svg)

I chose a nearest-centroid classifier because I could repeat the fit locally and compare every parameter. For each of the 13 measurements in the [Wine dataset](#data) I calculated the mean and standard deviation over the 144 training samples, then averaged the standardized measurements separately for each of the three cultivars. To classify a new sample I apply the same transformation and take the class whose center is closest in Euclidean distance.

The file I pass from training to release contains the means, scales and three class centers as numbers in JSON, together with a format identifier and the digest of the dataset. The function that makes the prediction lives in [pipeline.py](pipeline.py). This way I can read the parameters without asking Python to reconstruct an object from a [pickle file](https://docs.python.org/3/library/pickle.html#module-pickle).

## Run locally

I used CPython 3.14.3. The project supports CPython 3.13 and 3.14. With [uv](https://docs.astral.sh/uv/) installed, run the following command from the repository root to install the versions in [uv.lock](uv.lock) using wheels.

```sh
uv sync --locked --no-build
```

### Reproduce the checks

To try the pipeline without managing a key, run the following command after installing the dependencies. [check.py](check.py) generates a temporary key in memory and runs the checks in a temporary directory. It prints a JSON report to the terminal.

```sh
uv run --offline --no-sync python check.py
```

In my [reference run](check-result.json) the model classified 31 of the 34 validation samples correctly. I then rounded all 39 coordinates of the three centers, leaving the means and scales alone. When I kept one decimal place I got the same prediction for every sample, although the file had changed from 1,406 to 809 bytes.

| Coordinates | Correct | Labels that changed | Release decision |
| --- | ---: | ---: | --- |
| Original | 31/34 | 0 | Signed |
| One decimal place | 31/34 | 0 | Rejected |
| Whole numbers | 31/34 | 2 | Rejected |

Rounding to whole numbers cost me a correct prediction on sample 5 and corrected a mistake on sample 14. These two changes canceled each other out in the accuracy score. The release job caught both versions when it compared the candidate with its own fit.

![The closest class changes from 0 to 1 for sample 5 and from 2 to 1 for sample 14 when I round the centers to whole numbers.](figures/secure-distances.png)

The report also includes the confusion matrix, the two samples' distances to each center and the digests of two revisions of the same classifier. Both revisions have the same model digest. Their manifest digests differ because the revision number is part of the signed document. Changing the Python version, source bytes or lockfile can also change the manifest digest, so use the one printed by your own release job.

### Test the command line

I wanted to check what would happen if I gave the prediction service an older file whose signature it could still verify. [test_cli.py](test_cli.py) runs the three commands in separate processes, using a fresh key pair for each test. For the release command I replace the interactive password prompt in the test so the command can read the passphrase from a pipe and decrypt the temporary key.

```sh
uv run --offline --no-sync python -m unittest -v
```

Both releases give class `0` for sample 5 when I supply the digest that belongs to each one. When I keep the digest of the second release and supply the first file, the command exits without returning a prediction. The tests also check that a change to the candidate leaves the last approved release usable and that a failed file replacement leaves no temporary file behind.

## Train, release and predict

Create a private working directory outside the checkout. In Bash use `WORK=$(mktemp -d)`. In PowerShell 7 use the following commands.

```powershell
$path = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
$WORK = (New-Item -ItemType Directory -Path $path).FullName
```

From either shell, fit the classifier and write the candidate into that directory.

```sh
uv run --offline --no-sync python pipeline.py train "$WORK/candidate.json"
```

For the release step, generate a temporary password-protected Ed25519 key with OpenSSL 3. Enter its password at the prompts. Only the release process needs the private key.

```sh
openssl genpkey -algorithm ED25519 -aes-256-cbc -out "$WORK/private.pem"
openssl pkey -in "$WORK/private.pem" -pubout -out "$WORK/public.pem"
uv run --offline --no-sync python pipeline.py promote "$WORK/candidate.json" "$WORK/private.pem" "$WORK/release.json" --revision 2
```

Copy the `manifest_sha256` value printed by `promote` into `APPROVED`. In Bash use `read -r APPROVED` and in PowerShell use `$APPROVED = Read-Host`, then paste the digest and press Enter. In a deployment the public key and this digest have to reach the service through trusted configuration independent of the file it is about to load.

```sh
uv run --offline --no-sync python pipeline.py predict "$WORK/release.json" "$WORK/public.pem" --expected-manifest "$APPROVED" 13.24 2.59 2.87 21 118 2.8 2.69 0.39 1.82 4.32 1.04 2.93 735
```

These are the measurements for validation sample 5. The expected class is `0`. Discard the temporary files and key after the example.

## What the release checks

![The release job rejects a mismatch or accuracy below 85%. The prediction service rejects a release that fails verification.](figures/secure-training-pipeline.svg)

Before signing anything, `promote` verifies the SHA-256 digest of [wine.csv](wine.csv), repeats training and compares the candidate with the result byte for byte. I set the minimum validation accuracy to 85%, which means that at least 29 of the 34 samples have to be classified correctly. The job signs the manifest using [Ed25519](https://cryptography.io/en/latest/hazmat/primitives/asymmetric/ed25519/). The manifest records the revision, validation counts and Python version along with the SHA-256 digests of the model, dataset, training script and lockfile.

The service checks the signature over the exact manifest bytes and compares their digest with the one I approved. I need both checks because an earlier release may still have a valid signature. The service then verifies the manifest fields and model digest before decoding the parameters. It limits the size of the envelope to 32 KiB and rejects duplicate JSON fields, unexpected dimensions and nonfinite measurements.

The commands here run under one account. In a deployment I would keep the training process from changing the release job's inputs, accessing its signing key or editing the service configuration. If both fits use the same faulty code or poisoned data they can agree exactly. Recording the lockfile digest also tells me which file the release job read, without establishing which packages were running on that machine.

## How often to verify the model

I compared two ways of serving the same 34 samples. In one case I verified the release once and kept the model in memory for the batch. In the other I reopened the file and repeated all the checks for each sample. I alternated the order of the two measurements and checked that both returned the same labels.

![Across 100 batches, the median time for 34 predictions was 2.739 ms with one verification and 57.065 ms with verification for each row.](figures/secure-timing.png)

In the [original run](timings.csv) the median time per batch was 2.739 ms with one verification and 57.065 ms when I repeated the checks. I included the time spent reading and decoding the file, so the measurements also depend on the machine and its filesystem.

When I load the model once, every prediction in the batch uses the same parameters even if a new file arrives halfway through. A service that keeps that copy in memory needs a separate way to learn when the approved release changes.

I ran the two versions on the same batch in each round, so I could also compare them in pairs. I subtracted the time for one verification from the time for 34 verifications in each round and took the median of those 100 differences. Verifying once saved a median of 54.139 ms per batch in this run.

To check the recorded measurements, run [timing_summary.py](timing_summary.py) with Python 3.13 or 3.14. It uses only the standard library and reads the CSV next to the script by default. For each measurement it reports the median and the 95th percentile in milliseconds. For 100 rounds the latter is the 95th value after sorting the times from shortest to longest.

```sh
python timing_summary.py
```

To repeat the measurement, run [benchmark.py](benchmark.py) in the training environment. It skips five warm-up rounds and saves the next 100 in nanoseconds. The command below leaves the original measurements intact.

```sh
uv run --offline --no-sync python benchmark.py local-timings.csv
```

You can also read the measurements from your own run. The optional `--json` flag prints the results as JSON, including the number of rounds in which each method was faster.

```sh
python timing_summary.py local-timings.csv --json
```

I kept Matplotlib out of the training environment. To regenerate both PNG figures from the recorded data, run [plot.py](plot.py) in a separate environment with Matplotlib 3.10.8 installed.

```sh
python plot.py
```

## Data

S. Aeberhard and M. Forina (1992), [Wine](https://archive.ics.uci.edu/dataset/109/wine), UCI Machine Learning Repository, [doi:10.24432/C5PC7J](https://doi.org/10.24432/C5PC7J). The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I used the [scikit-learn distribution](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html) with a metadata row, zero-based class labels in the last column and LF line endings.

The measurement order is alcohol, malic acid, ash, alcalinity of ash, magnesium, total phenols, flavanoids, nonflavanoid phenols, proanthocyanins, color intensity, hue, OD280/OD315 of diluted wines and proline. Within each class I shuffled the rows with seed `17 + class_label` and reserved the first fifth, rounded down, for validation.
