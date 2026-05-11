@echo off
echo Starting the monolithic development environment...
:: Running the python orchestrator. This script properly manages subprocesses and Graceful exits.
python start_dev.py
pause
