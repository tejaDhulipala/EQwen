# Purpose
The purpose of this file is to log the results of all useful ML experiments to run so they may be analyzed later to design better experiments and techniques

# Format
This is the format required for each logged experiment:
## Experiment N (number increased sequentially from one): (brief, no more than 10-word overview of experiment)
### Experiment (precise description of exactly what was tested and commit commit hash)
### Reasoning for choices (1-4 paragraphs explaining why this experiment was run)
### Results (the experiment outcome, in however much detail is necessary)
### Analysis of Results (1-3 paragraphs explaining what the researcher things these results mean)

# Example
## Experiment 1: YOLO 26s on Video 1 and 2 Positives
### Experiment 
Train a YOLO26s on the positives in videos 1+2 and use video 0 as validation. Commit hash: ebda837
### Reasoning for choices
The YOLO26 family is the best CNN family for the COCO dataset for mAP. I chose small because I wanted something with good performance (not nano), but also something I could iterate quickly. This left me to choose between small and medium. However, small had a similar mAP to medium while being ~4x faster on inference, so I went with it. I chose this training fit to accurately evaluate the model’s ability to generalize. 
### Results
The model peaked at epoch 8 with a mAP of 0.48 and overfit afterwards.
### Analysis of Results
The model starts overfitting very quickly. I think this is because (from analyzing the composition of each video), the different videos have different sizes of starfish. To fix this I should try to train the model on all videos while keeping a validation set.

# Experiment Log
