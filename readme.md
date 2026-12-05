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

SyntheticNoiseIllusion/sni_phase3_train.py: Logistic Regression and Tiny FT-Transformer training

SyntheticNoiseIllusion/sni_phase3_xgboost.py: XGBoost training and evaluation

SyntheticNoiseIllusion/results/phase3: Logisitc Regression and FT-Transformer outputs

SyntheticNoiseIllusion/results/phase3_xgboost/ : XGBoost outputs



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








Final Results and Reproducibility


The final evaluation uses:

Datasets: Droidware, EMBER2024 PDF subset, VirusTotal-Quark-K5

Synthetic corruption rate: 5% of training labels

Corruption mechanisms: random, boundary, subgroup

Seeds: 4371, 4372, 4373

Training treatments: uncleaned, aqua_filtered, random_removed

Downstream classifiers: Logistic Regression, XGBoost, Tiny FT-Transformer

Primary metric: test AUROC

Secondary metrics: average precision and label-noise detection F1



  Saved Experiment Outputs

Logistic Regression and Tiny FT-Transformer results are stored under:

SyntheticNoiseIllusion/results/phase3/

XGBoost results are stored under:

SyntheticNoiseIllusion/results/phase3_xgboost/

The per-run model_summary.csv files contain the dataset, corruption mechanism, seed, training treatment, classifier, test AUROC, and additional evaluation metadata.




Consolidated Evaluation Files

The complete evaluation uses the following files:

split.csv: frozen dataset partitions and original labels

scores.csv: held-out test predictions for the model comparisons

errors.csv: sampled classification errors

checker_output.txt: full output from the course verification checker


Git Large File Storage (Git LFS)
The final scores.csv file is stored using Git LFS due to its size. Git LFS must be
 installed to retrieve the complete prediction file when cloning the repository.

From the project root, run:
git lfs install
git lfs pull
The complete prediction file is located at 
final_submission/scores.csv. The file contains the held-out prediction scores for all 243 experimental runs.


The final prediction scores are consolidated from the saved Phase-3 prediction artifacts using build_final_scores.py. This script combines the existing Logistic Regression, Tiny FT-Transformer, and XGBoost predictions without retraining the classifiers.

From the project root directory, run:

python build_final_scores.py --project-root . --split combined_split.csv --output final_submission

The consolidated scores.csv contains the held-out predictions used to evaluate the complete 243-run experiment.


Verify Final Results

From the project root directory, run:

python General\check_final_checkpoint.py `
  --split final_submission\split.csv `
  --scores final_submission\scores.csv `
  --errors final_submission\errors.csv `
  --metric auroc `
  --reference uncleaned `
  --direction higher `
  > final_submission\checker_output.txt

This command uses uncleaned training as the reference and test AUROC as the primary metric, with higher AUROC indicating better performance.

The checker completed the full 243-run evaluation.













Final Checkpoint

The final checkpoint was an earlier single-seed VirusTotal experiment and is preserved separately from the completed 243-run evaluation. The final experiment uses three seeds, three datasets, three corruption mechanisms, three classifiers, and three training treatments.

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

Phase 3 — Classifier Training: Trains Logistic Regression, XGBoost and FT-Transformer under the three training treatments and evaluates performance on the frozen test partitions.



To run the pipeline for VirusTotal-Quark-K5, execute the following commands from Project/AQuA:

.\.venv\Scripts\python.exe ..\SyntheticNoiseIllusion\sni_phase1_inject.py --dataset VirusTotal-Quark-K5 --repeats 3

.\.venv\Scripts\python.exe ..\SyntheticNoiseIllusion\sni_phase2_clean_controls.py --dataset VirusTotal-Quark-K5 --repeats 3

.\.venv\Scripts\python.exe ..\SyntheticNoiseIllusion\sni_phase3_train.py --dataset VirusTotal-Quark-K5 --repeats 3 --epochs 20 --patience 4

The pipeline can also be run with --dataset Droidware or --dataset EMBER2024.

Existing experiment outputs are verified before being reused. The dataset partitions are not regenerated by these commands.