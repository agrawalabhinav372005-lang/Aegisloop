# Dependencies

Python 3.12 is required. `pyproject.toml` declares dependency ranges for the package. `requirements.txt` installs the package in editable mode with the `dev` extra so that code edits are visible without reinstalling.

| Dependency | Role |
| --- | --- |
| NumPy | Numeric arrays and global random seeding. |
| Matplotlib | Expert-fit EDA figures rendered headlessly. |
| PyYAML | Safe parsing of YAML configuration. |
| PyTorch | CPU random sampling and deterministic algorithm control now, expert and controller training in later phases. |
| scikit-learn | Planned Ridge expert and preprocessing. The smoke run records its installed version. |
| pytest | Unit and integration testing through the `dev` extra. |
| setuptools | Package build and editable installation. |

## Fresh Windows setup

Run from the repository root. With the Windows Python launcher and Python 3.12 installed, use PowerShell. If the launcher is unavailable, call the Python 3.12 executable directly for the first command.

~~~powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install "torch>=2.5,<3" --index-url https://download.pytorch.org/whl/cpu
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pip check
~~~

For another platform, use the matching CPU wheel instructions and your virtual environment's Python executable. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

The install specification uses version ranges. For a repeatable experiment environment, keep the run metadata alongside the original dependency snapshot, platform details, and source revision or source copy. Use `python -m pip freeze --exclude-editable` to capture installed dependencies separately from the local editable package.
