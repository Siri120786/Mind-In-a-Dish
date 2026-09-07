# Contributing — Team Workflow

## Branches

| Branch | Owner | Scope |
|---|---|---|
| `main` | everyone (protected-ish, merge only working code) | integrated project |
| `stage1-donor` | Person A | `src/stage1_donor_selection.py` |
| `stage2-phenotyping` | Person B | `src/stage2_phenotyping.py` |
| `stage3-twin` | Person C | `src/stage3_digital_twin.py` |
| `stage4-drug` | Person D | `src/stage4_drug_prediction.py` + `app.py` |

## Daily flow

1. `git checkout your-branch`
2. `git pull origin main` — pull in whatever's landed from others before you start work each day
3. Build against the function signatures already in your stub file. Don't change the function name or its inputs/outputs without telling the team in chat first — other stages and the dashboard depend on that contract.
4. Commit often, in small chunks: `git commit -m "stage2: add feature extraction for firing rate"`
5. Push your branch: `git push origin your-branch`

## Opening a PR

- Open a PR into `main` as soon as your function **runs end-to-end**, even on mock/dummy data — don't wait for it to be polished.
- PR description: one line on what it does + what data it currently uses (real or mock).
- Anyone can merge their own PR once it runs without errors — we don't need approval gates for a 4-day build, just don't merge something that crashes `app.py`.

## If two people need the same thing

If your stage needs something another stage owns (e.g., Stage 3 needs Stage 2's output format), don't wait — agree the exact shape (a dict, a DataFrame, whatever) in the group chat, write your side against that agreement, and adjust later if needed. Mock the other person's output locally in the meantime.

## Daily check-in (15 min, same time every day)

Each person answers just three things:
1. What did I finish yesterday?
2. What am I doing today?
3. Am I blocked on anything from someone else's stage?
