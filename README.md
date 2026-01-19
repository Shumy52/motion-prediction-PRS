Motion-Prediction using the SDD (Stanford Drone Dataset)

___ 

Target:

Predict where objects (people, cyclists, cars) in the video will go next. Since the future is uncertain, the goal is to predict multiple possible paths, each with a different probability (certainty).

___ 

The Data:

We are using the Stanford Drone Dataset (SDD).

    Input: Text files containing pixel coordinates (x,y) of tracked objects over time.

    Visuals: Top-down drone videos of various campus scenes (intersections, roundabouts, etc.).

___

Execution:
1. The Architecture

We are chaining two concepts together: GRU + MDN.

    GRU (Gated Recurrent Unit): The "Memory." It looks at the past movement (e.g., the last 3 seconds) to understand the object's speed and direction.

    MDN (Mixture Density Network): The "Predictor." Instead of predicting exactly one future point (which is usually wrong), it predicts a probability cloud (Gaussian Mixture). This allows the model to say: "There is a 70% chance they go left, and a 30% chance they go right."

2. The Pipeline

    Preprocessing:

        Load the annotation text files.

        Convert raw coordinates (x,y) into displacements (Δx,Δy). This helps the model learn "velocity" rather than specific pixel locations.

        Split data into "observed" (past) and "target" (future) chunks.

    Training:

        Feed the past displacements into the GRU.

        Pass the GRU output to the MDN.

        Calculate loss using Negative Log Likelihood (NLL) (basically measuring how well our probability cloud covers the actual ground truth).

    Visualization:

        Take a video frame.

        Draw the past trajectory (Green).

        Sample from the MDN to draw multiple predicted future paths (Red/Blue/etc.), adjusting opacity based on how probable that path is.

___

Referenced Papers:

    Social LSTM: CVPR16_Social_LSTM.pdf - The foundational paper for trajectory prediction.

    Mixture Density Networks: Bishop 1994 - The original paper explaining why we predict distributions, not just points.

To refine:

Refs:
    https://deepwiki.com/realcrane/Human-Trajectory-Prediction-via-Neural-Social-Physics/2.1-stanford-drone-dataset-(sdd)