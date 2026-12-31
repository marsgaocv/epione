<!-- Banner -->
<p align="center">
  <img src="https://github.com/aristoteleo/epione/blob/main/epione_guide/_static/logo.png" alt="Epione Logo" width="400"/>
</p>

<div align="center">

# Epione

***Generative Cartography of Single-Cell Epigenomes***

**A Python framework for single-cell epigenomic analysis**

[![][github-release-shield]][github-release-link]
[![][python-shield]][python-link]
[![][license-shield]][license-link]<br/>
[![][github-contributors-shield]][github-contributors-link]
[![][github-forks-shield]][github-forks-link]
[![][github-stars-shield]][github-stars-link]
[![][github-issues-shield]][github-issues-link]<br>

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Status: Early Development](https://img.shields.io/badge/Status-Early%20Development-orange.svg)]()
[![Single-Cell](https://img.shields.io/badge/Single--Cell-Epigenomics-purple.svg)]()

</div>

## What is Epione?

**Epione** is a Python framework for **single-cell epigenomic analysis** and **generative modeling**. Named after the Greek goddess of healing, Epione aims to provide tools for understanding epigenomic landscapes in single cells.

> ⚠️ **Version 0.0.1**: This is an early development version. Core features are still being implemented.

## SSA and ACESO experiment results

[Research overview](GOAL.md) · [Methods](METHODS.md) · [How to read the run records](RESEARCH.md#reading-the-history)

- **Mouse ATAC, P46.** Cell-specific routing reduced centered error by 0.50% versus shared routing on replicate 2 (95% CI 0.31–0.74%). Both used replicate 1 labels at the same 64 regions. [Experiment](experiments/mouse/README.md) · [Full results](research/ssa_aceso/pilot/pilot46/results.tsv) · [Run records](experiments/mouse/runs)
- **Long context, P26.** At 1 Mb, SSA at 6.25% density ran 9.19× faster in the attention core and 1.033× faster end to end than fused dense on one L40S. [Context and fine-tuning](experiments/context/README.md) · [Kernel comparisons](experiments/ssa_aceso/README.md)
- **Human variant screening, P31-F.** Among 836 variants, SSA recovered 98.8% of Original ACESO’s top 84 fetal predictions and 95.2% of its adult predictions. These percentages measure agreement with the model. [Screening and routing](experiments/human/README.md) · [Comparison with GTEx measurements](experiments/variant/README.md)

Earlier experiments cover [integration](experiments/integration/README.md), [mouse training](experiments/mouse_training/README.md) and [residual baselines](experiments/residual/README.md). Each experiment page explains the comparisons and links to evidence. Its `runs/` folder records individual jobs, including failed attempts.

## Installation

**From source:**
```bash
git clone https://github.com/aristoteleo/epione.git
cd epione
pip install -e .
```

> 📋 PyPI release coming in future versions

## Basic Usage

```python
import epione as epi

# Basic functionality coming soon
# Check documentation for current capabilities
```

## Requirements

- Python 3.10+
- Core dependencies:
  - `numpy`, `pandas`, `scipy`
  - `anndata`
  - Additional dependencies will be defined as features are implemented

## Documentation

Documentation is being developed and will be available at the project website. Current documentation drafts are in the `epione_guide/` directory.

## Development Status

**Version 0.0.1** includes:
- Project structure and basic setup
- Initial documentation framework
- Core package skeleton

**Coming in future versions:**
- Single-cell data processing utilities
- Generative modeling tools
- Visualization functions
- Comprehensive tutorials and examples

## Contributing

This project is in early development. We welcome:

- Feature suggestions and feedback
- Bug reports and issues
- Documentation improvements
- Code contributions

## License

This project is [GPL 3.0](./LICENSE) licensed.

---

**Built for the single-cell epigenomics community**

<!-- Links -->
[github-contributors-link]: https://github.com/aristoteleo/epione/graphs/contributors
[github-contributors-shield]: https://img.shields.io/github/contributors/aristoteleo/epione?color=c4f042&labelColor=black&style=flat-square
[github-forks-link]: https://github.com/aristoteleo/epione/network/members
[github-forks-shield]: https://img.shields.io/github/forks/aristoteleo/epione?color=8ae8ff&labelColor=black&style=flat-square
[github-issues-link]: https://github.com/aristoteleo/epione/issues
[github-issues-shield]: https://img.shields.io/github/issues/aristoteleo/epione?color=ff80eb&labelColor=black&style=flat-square
[github-license-link]: https://github.com/aristoteleo/epione/blob/main/LICENSE
[github-release-link]: https://github.com/aristoteleo/epione/releases
[github-release-shield]: https://img.shields.io/github/v/release/aristoteleo/epione?color=369eff&labelColor=black&logo=github&style=flat-square
[github-stars-link]: https://github.com/aristoteleo/epione/network/stargazers
[github-stars-shield]: https://img.shields.io/github/stars/aristoteleo/epione?color=ffcb47&labelColor=black&style=flat-square

[python-link]: https://www.python.org/
[python-shield]: https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white&style=flat-square
[license-link]: https://github.com/aristoteleo/epione/blob/main/LICENSE
[license-shield]: https://img.shields.io/badge/license-GPL%203.0-white?labelColor=black&style=flat-square
