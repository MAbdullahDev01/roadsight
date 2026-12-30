# Training

- YOLO's following weights will be used:
  - yolo26n.pt

- Current goal is to train the model to draw boxes around damage detected

- Training is done on google colab due to hardware restrictions
- Training script used:
  - [training.py](../src/scripts/train.py)

## Future plans:

- Use semantic masks to pinpoint damage exactly and differentiate easily between overlapping damage 
- Train a model from scratch

## First training run

- Training stopped at 70 epochs as no improvement was seen in the last 10 epochs
- Best result at epoch 60
- [results](./run_data/results.svg)
- [Confusion Matrix](./run_data/confusion_matrix.svg) shows cracks has the highest confusion
- Highest instances were of cracks
- Lowest instances were of pothole

## Understanding how Precision, Recall, F1 score work

### Precision

- Uses prediction as its base
- True positive: An image correctly identified with its class
- False positive: An image incorrectly identified with its class, but claimed to be correct
```math
Precision = True Positive/(True Positive + False Positive) 
```

### Recall

- Uses truth as its base
- Total Truth Sample: Actual images with confirmed damage of specific class(es)
- Total Truth Sample can be said to be the sum of True Positive and False Negative
```math
Recall = True Positive/Total Truth Sample
```

### F1 score

- Balance of Precision and Recall
