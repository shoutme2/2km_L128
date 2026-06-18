# Git Quickstart

Use this from:

```bat
cd /d C:\Users\yk\wavefront\2km\L128
```

## First Setup

Install Git for Windows or use GitHub Desktop. Then:

```bat
git init
git branch -M main
git status
git add .
git commit -m "Initial L128 passive longstream workflow"
```

Create an empty GitHub repository, then connect it:

```bat
git remote add origin https://github.com/YOUR_ID/YOUR_REPO.git
git push -u origin main
```

## Daily Use

Check changes:

```bat
git status
```

Commit code changes:

```bat
git add README.md *.py *.bat *.md skills agents
git commit -m "Describe the change"
git push
```

Get latest code on another machine:

```bat
git clone https://github.com/YOUR_ID/YOUR_REPO.git
cd YOUR_REPO
```

Update an existing clone:

```bat
git pull
```

## What Should Not Be Committed

These are ignored by `.gitignore`:

```text
cache_l128/
results_*/
datasets/
sample_*.npz
*.npz
*.zip
```

If `git status` shows huge generated files, do not commit them. Move them outside the repo or add a more specific ignore rule.

## Useful Checks

Show staged files before committing:

```bat
git diff --cached --name-only
```

Undo staging while keeping the file:

```bat
git restore --staged path\to\file
```

See commit history:

```bat
git log --oneline --decorate -10
```

