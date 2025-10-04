# SF3 Agent

SF3-Agent is a Python-based reinforcement-learning toolkit for Street Fighter III: 3rd Strike.  
It bundles computer-vision modules (OpenCV/mss) to read the fight state directly from the emulator window, a high-performance input layer (pydirectinput) for frame-precise joystick commands, and a clean gym-style interface so you can plug in any modern RL algorithm.  
The repo ships with a full CI pipeline (GitHub Actions on Windows), Black/Flake8 enforcement, pre-commit hooks, Dependabot security updates, pytest coverage, and reproducible dependency locks—so you can focus on training the strongest AI to parry Daigo-style instead of wrestling with tooling.

[![CI](https://github.com/tevoice2015/SF3_AGENT/actions/workflows/ci.yml/badge.svg)](https://github.com/tevoice2015/SF3_AGENT/actions/workflows/ci.yml)

## Como clonar

```bash
git clone https://github.com/tevoice2015/SF3_AGENT.git
cd SF3_AGENT
```

## Dependencias

```bash
pip install -r requirements.txt
```

## Como correr los tests

```bash
pytest
```
