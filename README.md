<<<<<<< HEAD
# PrefillNet-Image-Inpainting

Minimal scaffold for a PrefillNet-style image inpainting project.

## Project layout

```text
PrefillNet-Image-Inpainting
│
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
│
├── code
│   ├── train_prefillnet.py
│   ├── inference_prefillnet.py
│   ├── human_inpaint.py
│   └── eval_metrics.py
│
├── datasets
│   └── README.md
│
├── assets
│   ├── architecture.png
│   ├── example_input.png
│   └── example_output.png
│
├── docs
│   └── PrefillNet_Project_Report.pdf
│
└── results
    └── sample_results.png
```

## Setup

Create a virtual environment and install dependencies.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Quick smoke run (stubs)

These scripts are scaffolds (they do not train a real model yet) but they are runnable and demonstrate expected CLI interfaces.

```bash
python code/train_prefillnet.py --help
python code/inference_prefillnet.py --help
python code/eval_metrics.py --help
python code/human_inpaint.py --help
```

## Notes

- Image/PDF assets in `assets/`, `docs/`, and `results/` are placeholders in this scaffold. Add your real files there.
- Put datasets under `datasets/` (see `datasets/README.md`).
=======
