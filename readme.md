This project examines whether AQuA-based label filtering improves malware detection under different types of synthetic label corruption.

We test three corruption methods: random label flips, boundary-focused flips targeting difficult observations, and subgroup-concentrated flips. We compare uncleaned training, AQuA-filtered training, and class-matched random removal using Logistic Regression and a small FT-Transformer. AUROC is the primary evaluation metric.

Repository Structure

Directory / File

Purpose

virusTotalQuark/ : Dataset audit, splitting scripts, and split metadata

Droidware/: Dataset audit, splitting scripts, and split metadata

EMBER 2024/: Dataset audit, feature extraction, and splitting

General/: Data loading, corruption utilities, model helpers, and checkpoint checker

SyntheticNoiseIllusion/sni_phase1_inject.py: Synthetic label injection

SyntheticNoiseIllusion/sni_phase2_clean_controls.py :AQuA filtering and random-removal controls

SyntheticNoiseIllusion/sni_phase3_train.py : Classifier training and evaluation

SyntheticNoiseIllusion/sni_validation_threshold_pilot.py :Checkpoint prediction generation

SyntheticNoiseIllusion/sni_leakage_audit.py : Cross-partition leakage audit

Datasets and Copyright

The source datasets can be obtained from their original publishers:

VirusTotal-Quark-K5: https://doi.org/10.34894/XV84Z8

Droidware: https://doi.org/10.17632/x7sb4g2kkv

EMBER2024: https://github.com/FutureComputing4AI/EMBER2024

All datasets remain the property of their respective authors or rights holders and are subject to their original licenses and terms of use. This repository does not claim ownership of the source datasets. Original data should be obtained directly from the sources above.

Dependencies

The project was developed using Python 3.10 on Windows.

Main dependencies:

NumPy

pandas

SciPy

scikit-learn

XGBoost

PyTorch

Cleanlab

AQuA

Install the project dependencies using the provided environment or dependency configuration. Some packages are also required by AQuA itself.

The PROJECT_ROOT variable in General/dataLoader.py may need to be changed to match the local project directory.

AQuA Framework

The project uses the official AQuA framework:

https://github.com/autonlab/aqua

Clone AQuA into the root project directory:

git clone https://github.com/autonlab/aqua.git AQuA
cd AQuA
git checkout 84d3abd1c6e64b09057de854c4f908e733598457

The experimental pipeline uses AQuA's Aqdata and CleanLab components through a custom driver. It does not use AQuA's full benchmark runner.

AQuA source code is not included in this repository.



Final Checkpoint

The checkpoint results and supporting files are located in:

SyntheticNoiseIllusion/results/checkpoint_validation_pilot/

The directory contains split.csv, scores.csv, errors.csv, and the complete checker output, along with supporting metadata and audit results.

The checkpoint uses VirusTotal-Quark-K5 with 5% random label corruption, repeat 1, and seed 4371.

Regenerate Checkpoint Predictions

After preparing the original dataset partitions and Phase 1/2 assignments, run the following from Project/AQuA:

.\.venv\Scripts\python.exe ..\SyntheticNoiseIllusion\sni_validation_threshold_pilot.py --dataset VirusTotal-Quark-K5 --repeat 1 --mechanism random

This retrains the six checkpoint models, selects classification thresholds from validation predictions, and regenerates the checkpoint CSVs.

The threshold-selection rule maximizes validation recall while keeping validation false-positive rate at or below 5%.

Note: Running this script may overwrite existing checkpoint files. Preserve the submitted results before regenerating them.

Verify Checkpoint Results

From Project/AQuA:

.\.venv\Scripts\python.exe ..\General\check_final_checkpoint.py --split "..\SyntheticNoiseIllusion\results\checkpoint_validation_pilot\split.csv" --scores "..\SyntheticNoiseIllusion\results\checkpoint_validation_pilot\scores.csv" --errors "..\SyntheticNoiseIllusion\results\checkpoint_validation_pilot\errors.csv" --metric auroc --reference uncleaned --direction higher


Experimental Pipeline

The experiment consists of three phases.

Phase 1 — Noise Injection: Introduces random, boundary-focused, and subgroup-concentrated label corruption into the training data. Validation and test labels remain unchanged.

Phase 2 — AQuA Cleaning: Identifies suspected label errors using AQuA and saves filtering masks. Random-removal controls are generated to match AQuA's removal counts by observed class.

Phase 3 — Classifier Training: Trains Logistic Regression and FT-Transformer under the three training treatments and evaluates performance on the frozen test partitions.

To run the pipeline for VirusTotal-Quark-K5, execute the following commands from Project/AQuA:

.\.venv\Scripts\python.exe ..\SyntheticNoiseIllusion\sni_phase1_inject.py --dataset VirusTotal-Quark-K5 --repeats 3

.\.venv\Scripts\python.exe ..\SyntheticNoiseIllusion\sni_phase2_clean_controls.py --dataset VirusTotal-Quark-K5 --repeats 3

.\.venv\Scripts\python.exe ..\SyntheticNoiseIllusion\sni_phase3_train.py --dataset VirusTotal-Quark-K5 --repeats 3 --epochs 20 --patience 4

The pipeline can also be run with --dataset Droidware or --dataset EMBER2024.

Existing experiment outputs are verified before being reused. The dataset partitions are not regenerated by these commands.