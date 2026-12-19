@echo off
rem Build the wheel and install it into the venv and the system Python (Windows). Linux/macOS: use `make build`.
cd /d %~dp0
echo - cleaning
del /q /f "%~dp0dist\*.*" 2>nul
echo - building
call "%~dp0.venv\Scripts\activate"
uv build
uv sync --all-extras
echo - install on venv
for %%f in ("%~dp0dist\commodities_quant-*.whl") do uv pip install --force-reinstall --no-deps "%%f[all]"
echo ------------------------------------
commodities-quant --version
