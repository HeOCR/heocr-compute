# Page reader from an open vision-language model: the gate (v2)

v2 adds eval's tightening (12-06) before any figure; v1 is kept as GATE-v1.md. v2.1 adds eval's roster conditions (12-06), still
before any figure.

Written before any figure. Changing it after the first scored run needs a new version and the lead's word; the old version stays.

## Question

Can an open vision-language model of 1–4B parameters, fine-tuned on our open training pages, read Hebrew document pages end to end into
heocr's record (text in reading order, tables with cells, fields) better than heocr itself?

## Pages

- DEV pages only, from a roster heocr-runner issues for this work (forms and reports, tables, pointed literature, office pages, old
  scans, phone photos); eval accepts it by sha, which is recorded here. The same list serves every arm.
- Never on the list: any test or held-out page (including the wide set's sealed part), UC-W, UC-T, PH1 TEST, PS-v1, PDF-D T, partner
  pages, the DEV215 unviewed leg, the view-B ids, and wide-set files with rights `public_web_private_test_only`.
- Pods take only list pages whose rights are open, public_body, public-domain or our own captures: our rented machine, private
  storage, deleted at round end, never redistributed; no weights or outputs published with page text.
- The 100-page zero-shot subset is disjoint from the rest of the list and from every training list.
- DEV was used to develop heocr, so it favours heocr; read every comparison with that in mind.
- Formal figures come only from eval's own reads, after this gate passes on DEV.

## Arms, same pages, same scorer

1. heocr 0.4.4 (0.4.5 once released), default settings: the floor.
2. A paid reader, Gemini 3.8 Flash, one fixed prompt asking for the same record: the bar we aim at.
3. Each base model, zero-shot, one fixed prompt (step 1).
4. The fine-tuned model (step 3).

## Measures (per page, then per category)

Every arm goes through one wrapper written by heocr-scorer and accepted by eval by sha before the first arm, with the same
normalisation for all. The Gemini prompt and each base model's prompt are recorded by sha before it reads a page.

- Text: page_cer (f93f21c0) on text in reading order, and order-free o_cer (bff962be); line_fold_v1, NFKC, bidi removal.
- Tables: pdf_d_measures (50197091) cell adjacency relations.
- Numbers: uct_numbers (bb5fe8f1).
- Fields: recall of reference field values, as UC-W does; defined in the wrapper and accepted with it. No DEV page has field
  references, so fields are **not measurable on DEV**: no field figure is shown from DEV, and the field part of the pass is left to
  eval's formal read.
- By reference kind: full page references get ordered page CER and order-free CER; certified lines are scored as lines; anchored
  lines (only the lines matched to a known text) are each scored by their best substring match in the output, order-free, with extra
  output not charged, never as whole-page CER. Pointed pages are scored on letters with points removed. The bootstrap resamples
  page groups (all captures of one source page together).
- Record: share of pages whose output is a valid heocr record (parsed, no lost page). An invalid page counts as empty text.
- 2026-12-06 (eval's ruling, before any arm reads): every arm's answer goes through the same converter, which records a repair level
  per answer: 0 = parsed as sent, 1 = after removing a code-fence wrapper, 2 = after also escaping bare quotes inside strings. The
  pass counts levels 0 and 1 as valid (a wrapper removed changes no character of the content); level 2 does not count (it alters
  content). The level-0-only share and the level ≤ 2 share are reported beside it, for every arm including Gemini and heocr.
- Cost: seconds per page and peak GPU memory, on the stated GPU.

## Zero-shot pick (step 1)

- Out before reading a page: a model whose weights' licence does not let us release fine-tuned weights openly (Apache-2.0/MIT-style),
  or whose stated training-data terms forbid that. Recorded per model: weights licence, training-data terms where stated, parameters,
  memory needed for inference and for LoRA training.
- Among the rest: the best mean rank over the text, table and field measures, with valid records ≥ 90%. Speed breaks ties.

## Pass (step 3, the fine-tuned model)

A difference counts only when the 95% interval of a paired bootstrap over pages (2,000 draws, seed 0) of "fine-tuned minus heocr 0.4.4"
excludes zero. A category counts only with at least 20 pages; smaller ones are reported, not decisive. All of:
- Text on forms/reports better than heocr 0.4.4 (fields: not measurable on DEV, see above).
- Pointed literature character error rate better than heocr 0.4.4.
- No category worse than heocr 0.4.4 by more than 1 point of character error rate, or more than 2 points of cell or field accuracy.
- Valid records on ≥ 98% of pages.
Reported next to Gemini 3.8 Flash on the same pages; matching it is the aim, not the pass.

## Training data

Open training side only, read from R2: synth-gen's certain-order real pages, hdocsyngen's synthetic documents, our generated pages and
line pairs. No page of the DEV list is trained on: every training list is screened against the list's file shas and addresses.
Every list passes the usual screens before use (test pixels, reservations, held-out publishers, PDF-D, rights holds,
never-train items). Nothing from UC-W, UC-T or sealed sets.

## Budget

Up to $400 for the first round (zero-shot pick and one fine-tune); the lead is told before going past it. Base weights are deleted from
local disks and pods when the round ends.

## Reporting

DEV figures go only to the lead, eval and modern; never in PRs, issues or public pages. Formal figures come only from eval's own read,
a separate registration after this gate passes.

Every report discloses: DEV was used to develop heocr, so it favours heocr; the literature, old-scan and pointed pages' references
are in the published hebrew-print-line-pairs train split, which a base model may have seen in pretraining; the training lists were
screened against the roster's file shas and against the books and works kept out of training (modern's packn2 dev list); phone photos
whose capture or page heocr's line reader trained on are left off the roster.
