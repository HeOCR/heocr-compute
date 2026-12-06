# Page reader from an open vision-language model: the gate (v1)

Written before any figure. Changing it after the first scored run needs a new version and the lead's word; the old version stays.

## Question

Can an open vision-language model of 1–4B parameters, fine-tuned on our open training pages, read Hebrew document pages end to end into
heocr's record (text in reading order, tables with cells, fields) better than heocr itself?

## Pages

- DEV pages only, from a list eval issues for this work (forms and reports, pointed literature, office pages, old scans, phone photos).
  No test page, held-out set, reservation, UC-W or UC-T page, sealed set or partner page. The list's digest is recorded here when it
  arrives; the same list serves every arm.
- Formal figures come only from eval's own reads, after this gate passes on DEV.

## Arms, same pages, same scorer

1. heocr 0.4.4 (0.4.5 once released), default settings: the floor.
2. A paid reader, Gemini 3.8 Flash, one fixed prompt asking for the same record: the bar we aim at.
3. Each base model, zero-shot, one fixed prompt (step 1).
4. The fine-tuned model (step 3).

## Measures (per page, then per category)

- Text: character error rate on the page's text in reading order, by heocr's usual scorer.
- Tables: cell content accuracy and structure (matched cells), by the usual table scorer.
- Fields: share of fields right, where the page has fields.
- Record: share of pages whose output is a valid heocr record (parsed, no lost page). An invalid page counts as empty text.
- Cost: seconds per page and peak GPU memory, on the stated GPU.

## Zero-shot pick (step 1)

- Out before reading a page: a model whose weights' licence does not let us release fine-tuned weights openly (Apache-2.0/MIT-style),
  or whose stated training-data terms forbid that. Recorded per model: weights licence, training-data terms where stated, parameters,
  memory needed for inference and for LoRA training.
- Among the rest: the best mean rank over the text, table and field measures, with valid records ≥ 90%. Speed breaks ties.

## Pass (step 3, the fine-tuned model)

All of:
- Fields and text on forms/reports better than heocr 0.4.4.
- Pointed literature character error rate better than heocr 0.4.4.
- No category worse than heocr 0.4.4 by more than 1 point of character error rate, or more than 2 points of cell or field accuracy.
- Valid records on ≥ 98% of pages.
Reported next to Gemini 3.8 Flash on the same pages; matching it is the aim, not the pass.

## Training data

Open training side only, read from R2: synth-gen's certain-order real pages, hdocsyngen's synthetic documents, our generated pages and
line pairs. Every list passes the usual screens before use (test pixels, reservations, held-out publishers, PDF-D, rights holds,
never-train items). Nothing from UC-W, UC-T or sealed sets.

## Budget

Up to $400 for the first round (zero-shot pick and one fine-tune); the lead is told before going past it. Base weights are deleted from
local disks and pods when the round ends.

## Reporting

DEV figures go only to the lead, eval and modern; never in PRs, issues or public pages.
