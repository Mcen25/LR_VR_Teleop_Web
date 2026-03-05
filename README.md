# LR VR Teleop Web

A browser-based teleoperation stack for robot data collection. Streams control inputs (including VR/XR) over the web to a robot, records episodes, and uploads datasets to [LeRobot](https://github.com/huggingface/lerobot) for imitation learning and other experiments.

## Overview

- **Web front-end** — runs in any browser; supports standard keyboard/mouse and WebXR (VR/AR) controllers
- **Real-time control** — low-latency communication between browser and robots.
- **Episode recording** — captures observations and actions during teleoperation sessions
- **LeRobot integration** — converts and uploads collected episodes to a LeRobot-compatible dataset format