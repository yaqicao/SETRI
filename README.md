README.md
1. Code Overview
This repository presents a medical text classification model that integrates hierarchical attention and conformal prediction.  Conformal prediction is adopted to eliminate the uncertainty of single-point prediction, producing reliable, confidence-guaranteed prediction sets and improving classification stability. Two experiments with sequence lengths of 512 (QA dataset) and 128 (QO dataset) are conducted to validate model performance under different text lengths.
2. Environment
Python 3.8+, dependencies: torch, numpy, pandas, scikit-learn, pytorch-pretrained-bert
4. File Description
- Model weights (.pth): Trained parameters for model inference.
- Dataset (.csv): Calibration and test sets for threshold calculation and evaluation.
- Main program: Implements model definition, feature extraction, conformal prediction and metric evaluation.
- class.txt: Defines classification labels.
4. Usage
Place BioBERT weights, model weights and datasets in the corresponding folders and run the main program. The code automatically performs repeated experiments under different confidence levels, and outputs classification accuracy, coverage rate and average prediction set size.