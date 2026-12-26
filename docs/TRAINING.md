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