# SaltCheck handoff

Last updated: 2026-12-04. Keep this file current after every major step.

## Goal
Competition project (event page: https://hpedsi.uh.edu/node/57).
- Submit a poster (PDF) and presentation; show the project on Monday 2026-12-07.
- Judged on: Innovation, Feasibility, Impact, Presentation.
- Benchmark: a first-place bioacoustics web app ("biodiversity-app"): audio Transformer
  with an added scoring head, explanation heatmap, web app.
- Inspiration: a Chevron visit where geologists were interpreting seismic images by hand.

## How the user wants to work
- Explain everything in simple words.
- One concrete plan, little back and forth.
- Lots of figures and screenshots for the poster and slides; real measured values only.
- Visual output that geologists can understand.

## The project
SaltCheck: finds salt in seismic images, shows where it is unsure, predicts its own
accuracy (IoU), and ranks which images a geologist should check first.
- Data: TGS Salt Identification Challenge (Kaggle).
- Models: U-Net from scratch, U-Net + ResNet34, SegFormer mit_b2 (V1: last 2
  Transformer layers fine-tuned; V2: whole encoder).
- Added: Monte Carlo dropout + flip check for doubt; small quality head.
- Depth test: train on shallow images, test on deeper ones.
- Split in code: 60% train, 10% validation, 15% quality head, 15% test.

## Files
- `saltcheck.py`: training, evaluation, figures. `QUICK = True` is a test run only.
- `app.py`: Gradio demo. Needs `outputs/segformer.pt` and `outputs/quality_head.pt`.

## Status (2026-12-04, about 22:10 laptop time; user said submission is at 11)
Full Kaggle run (Version 1) SUCCEEDED. 4000 images; 2400/400/600/600 split.
- Test IoU: U-Net scratch 0.748, U-Net+ResNet34 0.754, SegFormer 0.793
- Self-grading: error 0.134 (always guessing average: 0.247), rank correlation 0.754
- Check 20% (simulated): quality head 0.895, doubt only 0.893, random 0.834, best 0.956
  -> quality head is only marginally better than doubt only; say so.
- Bad images (IoU < 0.5): 51 of 95 caught in first 20%
- Depth test, shallow vs deep: actual 0.835 / 0.721, predicted 0.926 / 0.884
  -> self-grade is overconfident on unfamiliar data; say so.
- Analysis: 145.5 s per 1000 images

Output tab has `outputs_for_poster.zip` (5.19 MB) and folder `outputs/` (model files).
Not done: download (needs user's OK), poster, slides, PDF, `app.py` test, git commit.

## Version 2 (started about 22:20, result NOT yet known)
One change: whole SegFormer encoder fine-tuned (encoder max LR 6e-5, rest 6e-4); `saltcheck.py`
and `app.py` text updated to match. The numbers above are Version 1 (last 2 layers only) and
remain the fallback. Compare by validation IoU (V1 SegFormer best val 0.795), then report test.
V1 files are under Version 1 in the notebook's version history.
Deadline unclear: user first said 11, later "2 hours" (said about 22:12). Confirm.

## Version 3 (submitted about 9:57 PM user time, was Queued)
Version 2 stayed queued and was cancelled at the user's request. Version 3 = same change, but the
notebook trains SegFormer only (U-Net scores from V1, same split). `saltcheck.py` itself still
trains all three. Log: .../notebookf0c126f700/log?scriptVersionId=378326527
Laptop clock is 1 hour ahead of the user's real time. Deadline: 11 PM user time, 2026-12-04.

## Submission files (2026-12-04, from Version 1 only)
`submission/`: poster (earth theme, plus UH-red fallback) and slides, .pptx and .pdf, on the UH template.
Placeholders still to fill: Team [#], teammates, [Department]. `build_poster.py` is the generator
(needs the extracted figures and template paths from the old session; edit the .pptx files directly).
Submission instructions come from the organizer to selected teams.

Current versions: `submission/SaltCheck_Poster_v2` and `SaltCheck_Presentation_v2` (.pptx/.pdf).
User wants: Earth theme (not brown), very large text readable on a big screen, short check-mark
bullets, no dense paragraphs. Older non-v2 files are superseded.

LATEST (about 10:18 PM user time): `submission/SaltCheck_Poster_final` and
`SaltCheck_Presentation_final`. Author: Sakina Saifuddin (solo), Team 1, MS in Data Science and AI.
Academic title. Open: team-size rule (2-5?) vs solo; how to submit. Not confirmed submitted.

## Cloud handoff (2026-12-06)
Pushed to GitHub (repo was public at push time; user approved) to continue at claude.ai/code.
Only the `_final` poster and slides are in git; older drafts stay on the laptop.

## Next steps
1. Confirm the `_final` files were submitted; prepare for the Monday 2026-12-07 showing.
2. Later: download `outputs/segformer.pt` and `outputs/quality_head.pt` into `outputs/`, test demo.

## Open questions for the user
- Team registered (2-5 students)? Team number, poster template, exact deadline?
- Is a live demo allowed?
- OK from the Chevron contact before naming the company?

## Honesty rules for poster and talk
- Research prototype on small public 2D images, not ready for drilling decisions.
- Expert review is simulated. Do not put quick-run numbers anywhere.
- Do not use Chevron screens, data or photos, or imply Chevron uses or endorses it.
- Do not claim the method is new to the field.
- Not used: Seismic Foundation Model (future work); F3 and Parihaka (different task).
