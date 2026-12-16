# Publishing checklist

## 1. Put your GitHub username in the project

`YOUR-USERNAME` appears in 6 files. In the VS Code terminal (PowerShell), from this folder,
run this after changing `my-github-name` to your real GitHub username:

```powershell
$u = "my-github-name"
"README.md","pyproject.toml","mkdocs.yml","CITATION.cff","docs\getting-started.md","docs\validation.md" |
  ForEach-Object { (Get-Content $_ -Raw) -replace "YOUR-USERNAME", $u | Set-Content $_ -NoNewline }
```

## 2. Create the repository and push

On github.com: **New repository** → name `ecg-analyzer` → leave it empty (no README) → Create.

```powershell
git init
git add .
git commit -m "ECG Analyzer v0.2.0"
git branch -M main
git remote add origin https://github.com/<your-username>/ecg-analyzer.git
git push -u origin main
```

## 3. Turn on the extras (one time, in the repo's Settings)

| What | Where | Result |
|---|---|---|
| Documentation site | **Settings → Pages → Source: GitHub Actions** | Docs at `https://<you>.github.io/ecg-analyzer` (re-run the *Docs* workflow once) |
| MIT-BIH benchmark | **Actions → MIT-BIH benchmark → Run workflow** | `benchmarks/results.md` is filled in with real accuracy numbers (~10 min) |
| About box | gear icon next to **About** | Add the docs URL and topics: `ecg`, `hrv`, `pan-tompkins`, `biomedical-signal-processing`, `physionet`, `real-time`, `python` |

## 4. Optional: publish to PyPI (`pip install ecg-analyzer`)

1. Create an account on pypi.org → **Your projects → Publishing → Add a pending publisher**:
   repository `ecg-analyzer`, workflow `release.yml`, environment `pypi`.
2. Release:
   ```powershell
   git tag v0.2.0
   git push --tags
   ```

You can delete this file after publishing.
