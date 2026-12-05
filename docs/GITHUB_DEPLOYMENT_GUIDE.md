# GitHub and Streamlit Community Cloud Guide

This guide covers publishing Green AI Optimizer's source to GitHub and deploying it as a Streamlit Community Cloud app.

## Before you start

- Install Git for Windows and sign in to GitHub in your browser.
- Keep the project folder at `C:\GreenAI`.
- Decide whether the source repository should be public or private. A public repository can be viewed and copied by anyone.
- Do not commit uploaded models, datasets, experiment databases, `.env` files, or Streamlit secrets. The project `.gitignore` excludes these local/runtime files.

No API key is required by the current app. Validated model artifacts can be saved in `uploaded_models/`; uploaded test data is kept in the active app session. Neither belongs in the source repository.

## Publish the project to GitHub

### 1. Create an empty GitHub repository

On GitHub, choose **New repository**, enter a repository name such as `green-ai-optimizer`, choose Public or Private, and create it without adding a README, license, or `.gitignore`. The project already has those files where appropriate.

Copy the repository's HTTPS URL. It will look like `https://github.com/YOUR-USERNAME/green-ai-optimizer.git`.

### 2. Initialize and review the local repository

Open PowerShell and run:

```powershell
cd C:\GreenAI
git init
git branch -M main
git add .
git status --short
```

Review the staged file list before committing. It should include source code, documentation, workflow files, and dependency files. It should not include `.venv`, `datasets`, `tmp`, files under `uploaded_models` (except `.gitkeep`), `database/*.sqlite3`, model binaries, or secrets.

If a private file appears in the staged list, unstage it before continuing:

```powershell
git restore --staged PATH-TO-FILE
```

### 3. Commit and push

Replace the URL with the one copied from GitHub:

```powershell
git commit -m "Prepare Green AI Optimizer for deployment"
git remote add origin https://github.com/YOUR-USERNAME/green-ai-optimizer.git
git push -u origin main
```

Git may open a browser sign-in flow the first time you push. After the push finishes, refresh the GitHub repository page and confirm the project files are present.

For later changes, review and commit only the intended files:

```powershell
git status
git add .
git status --short
git commit -m "Describe the change"
git push
```

## Deploy on Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
2. Choose **Create app** and select the repository, `main` branch, and `app.py` as the app file.
3. Open **Advanced settings** before deploying and select Python 3.11, matching the version specified by the project's Windows setup instructions. Select **Deploy**. The root `requirements.txt` supplies Python dependencies, and `.streamlit/config.toml` supplies the app theme and upload limit.
4. Wait for dependency installation and startup. If startup fails, open the app's logs and address the first dependency or import error shown.
5. Smoke-check the Dashboard, Model Library, Upload Model validation, Model Analysis, Optimization, and Experiment History pages.

Updates pushed to the connected branch are used to update the deployed app. For setup details, see the [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [dependency guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

## Deployment behavior and limits

- Benchmarks and CodeCarbon estimates describe the machine running the app. In the cloud, they describe the cloud host, not the visitor's computer.
- Streamlit Community Cloud's local filesystem is not a durable database service. Experiment history, uploaded models, and downloaded MNIST data stored on the instance can be lost when the instance restarts or is rebuilt.
- Uploaded model binaries are intentionally not committed to GitHub. Users need to upload models and compatible labeled test data in the running app.
- The app installs PyTorch, torchvision, ONNX Runtime, and the other packages in `requirements.txt`. This is a substantial dependency set; installation time and available memory can constrain cold starts and model analysis on a hosted instance.
- The project has not been deployed from this workspace. The workspace currently has no Git repository or configured GitHub remote, so these steps must be completed before Community Cloud can build it.

## Optional local checks before publishing

From the project root, activate the existing virtual environment and run:

```powershell
.venv\Scripts\activate
python -m pytest -q
ruff check .
```

These commands run the project's test suite and lint checks locally before pushing.
