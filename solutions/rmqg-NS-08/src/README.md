# Reproduction

This solution is a single-file rule-based agent for NS-2026-08.

Commands are intended to be run from the official `NS-2026-08/` data root:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
python tools/check_format.py ..\submission
python tools/run_public_eval.py ..\submission --tasks public_tasks.jsonl
python checker/checker.py --tasks valid_tasks.jsonl --submission ..\submission
```

No model training, checkpoint export, external data, or network access is required.
