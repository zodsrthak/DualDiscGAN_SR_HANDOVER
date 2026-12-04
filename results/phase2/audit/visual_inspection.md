# Visual inspection of the init output (DIV2K val 0801-0900)

Reviewer: the project owner (user), recorded on 2026-12-04 at the reviewer's explicit instruction.
The verdict below is the reviewer's own; it was not written or decided by the assistant.

## What was reviewed

- The 4 contact sheets in `results/phase2/audit/alignment_colour/`
  (`contact_sheet_0801-0825.png`, `contact_sheet_0826-0850.png`, `contact_sheet_0851-0875.png`,
  `contact_sheet_0876-0900.png`), covering all 100 DIV2K validation images.
- Labelled copies of the same crops: `results/phase2/visual_review/labelled_*.png`
  (made by `scripts/labelled_contact_sheets.py`).
- Each triplet is a 128x128 centre crop, in the order **Bicubic | SR (init RGB) | HR (ground truth)**.
  That order was confirmed from the pixels: all 100 cells of the committed sheets are identical to
  triplets rebuilt from the hash-checked source images (`results/phase2/visual_review/layout_check.json`).

## Reviewer's assessment (as given)

- No obvious systematic alignment or displacement problems.
- No obvious widespread colour shifts or washed-out outputs.
- SR generally improves sharpness over bicubic.
- No obvious widespread severe reconstruction artifacts.
- Some fine-texture differences from HR remain.

## Limits

Only 128x128 centre crops were viewed, not whole images; the numerical whole-image checks in
`results/phase2/audit/alignment_colour/summary.json` (best shift (0,0) on 100/100, max |channel mean
difference| 1.21 grey levels, chroma ratio >= 0.937) cover the rest.

Verdict: PASS
