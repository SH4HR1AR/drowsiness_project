# Driver Drowsiness Detection System

A Python-based computer vision project designed to detect potential driver fatigue through real-time facial and eye movement analysis.

## Overview

This project uses computer vision and facial landmark detection to monitor driver alertness. It analyzes eye closure, yawning, and head movement to identify possible signs of drowsiness.

## Key Features

- Eye closure detection using EAR.
- Yawning detection using mouth geometry.
- Head tilt monitoring.
- Real-time visual monitoring.
- Arduino-based alert integration.

## Mathematical Approach

### 1. Eye Aspect Ratio (EAR)

Measures eye openness using facial landmarks.

\[
EAR = \frac{\|P_2-P_6\|+\|P_3-P_5\|}{2\|P_1-P_4\|}
\]

Detection threshold:

\[
EAR < 0.22
\]

### 2. Mouth Aspect Ratio (MAR)

Used to estimate mouth opening and identify potential yawning.

\[
MAR = \frac{d_1+d_2+d_3}{3d_4}
\]

Detection threshold:

\[
MAR > 0.55
\]

### 3. Head Tilt Estimation

Head orientation is monitored using facial landmark positions.

\[
\theta = \tan^{-1}\left(\frac{\Delta y}{\Delta x}\right)
\]

Configured tilt threshold:

\[
|\theta| > 25^\circ
\]

## Technologies Used

- Python
- OpenCV
- MediaPipe
- Arduino

## System Workflow

1. Capture video through a camera.
2. Detect facial landmarks using MediaPipe.
3. Calculate EAR and MAR values.
4. Monitor head orientation.
5. Evaluate detection thresholds.
6. Trigger an alert when configured conditions are met.

## Objective

To explore the application of mathematical analysis, computer vision, and embedded systems in developing a real-time driver-monitoring solution.

## Developer

**Shahriar Anik**

Computer Science & Technology Student
