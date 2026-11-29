# Evidence Model

The evidence model separates what a paper is, what the review claims, and how a
claim is cited.

## Objects

- **PaperMetadata**: retrieved bibliographic identity and source-specific metadata.
  Unknown year, DOI, publication status, keywords, or citation count remain unknown.
  Bibliographic fields are authoritative from retrieval; an extraction model must
  never overwrite title, authors, year, venue, DOI, URL, or publication status.
- **PaperCard**: structured fields such as problem, method, data, metrics, results,
  and limitations. Each field must retain its evidence origin.
- **EvidenceSpan**: source text plus source type, section/page, provider and position
  where available. Abstract and metadata evidence are weaker than verified full text.
  Bibliographic facts (authors, year, venue, DOI, publication status) carry their own
  metadata spans so they stay auditable, and they never become content claims.
- **Claim**: a sentence-level container for one or more atomic factual propositions.
- **AtomicClaim**: the smallest verifiable proposition inside a sentence. It is bound
  to a single cited paper's evidence. Numbers, strong language, access level and
  entailment are evaluated per atomic claim; evidence from different papers is never
  merged into one pool. When a clause carries several citations with no reliable way
  to attribute facts, every cited paper must independently support the whole clause.
- **Citation**: a reference to a paper in the final selected set; it is not evidence
  by itself until the cited paper supports the claim. A rule-ranked reserve paper that
  has not received semantic confirmation remains retrieval diagnostics, not citable
  evidence, and cannot satisfy an explicit minimum-reference requirement.

The implementation contracts are in app/schemas/paper_schema.py,
app/schemas/verification_schema.py, and app/schemas/global_evidence_schema.py.

Full-text model extraction uses bounded source chunks and records actual processing
coverage. See [有界全文分块抽取](../reference/full-text-extraction.md) for position semantics,
limits, and the distinction between processing coverage and evidence completeness.

## Evidence Flow

retrieved metadata/PDF
-> PaperCard + EvidenceSpan
-> Claim-Evidence Plan
-> generated sentence with citation
-> verify_claims / citation validation

Claim verification returns supported, partially_supported, unsupported, or
not_applicable, together with evidence IDs, snippets, access level, issues, and a
suggested revision. Each sentence result also carries its atomic claims; a sentence
is supported only when every atomic claim is supported by its own cited paper.

## Draft Release Boundary

Generated text starts as a private candidate. Under `draft_first`, Main may request
draft publication before semantic verification is complete. The Controller checks
substantive text, source identity and provenance, and citation validation before
publishing a labelled draft with its outstanding requirements. Known contradictions
and draft-blocking issues keep the candidate private.

Formal delivery requires the current version to pass independent Check and the final
quality gates. See the [delivery policy](draft-delivery-and-incremental-retrieval.md#草稿与正式正文)
for the release rules and status fields.

## Strength Rules

- Metadata can establish identity and bibliographic facts, not detailed methods,
  quantitative results, or author-intended limitations.
- Abstract evidence can support claims explicitly stated in the abstract; it cannot
  be silently promoted to full-text evidence.
- Numeric values and strong result language require matching evidence.
- Cross-language claims use configured concept aliases and still require semantic
  support.
- A citation count is a property of a paper/source, not the user's requested number
  of references. Source counts are stored separately in citation_count_by_source
  and must not be added together.
- Claim strength counts conservative source groups rather than paper IDs. DOI
  aliases identify the same paper; author/dataset dependencies are then combined
  transitively. Distinct DOIs alone do not demonstrate independence.
- The normalized last author is a grouping proxy, not verified team identity.
  Within that group, an unknown dataset prevents treating its papers as independent
  experiments. Unknown authors do not add independent groups; an entirely unknown
  set supports at most a single-source grade. Metadata remains unchanged, and the
  number of unique references cited by the review is counted separately.
- Source-strength policy changes invalidate old Check and draft fingerprints.
  Check reevaluates bound sources without editing the claim plan and blocks an
  overstated grade; Analysis must reauthorize it before release.

Evidence provenance must survive extraction, clustering, writing, repair, and
serialization. When evidence is insufficient, weaken/remove the claim, retrieve
more evidence within bounds, or report the limitation.

## Claim Wording Refinement

Optional wording refinement sends at most the first 12 claims in a route. Input and
output carry stable `claim_id` values; response order does not determine evidence
binding. The entire response must match the submitted count and exact ID set,
without duplicates, and contain nonempty text before any update is applied.
Unsubmitted claims and all evidence/type/strength fields remain unchanged.

Each proposed text must preserve the ordered sequence of numeric tokens, including
repetitions, signs, decimal values, exponents and percentages. A numeric change
keeps that claim's original text while other valid edits may proceed. Invalid batch
structure or identity keeps the entire batch unchanged and emits a diagnostic;
cancellation, budget and ownership errors still propagate. This is a lexical
guard, not proof of semantic equivalence: entailment and authorization gates still
evaluate the resulting claims.

## Independent Source and Verification Context

Extracted PaperCard fields never serve as their own source evidence. Content spans
must identify an abstract/full-text/table source and a valid position, page or URL;
new extraction additionally reads the original slice and stores source/span hashes.
Historical `explicitly_reported` flags are reauthorized at field, planning, theme
synthesis and writer boundaries. Lexical similarity only selects candidates.

Display text is capped at 360 characters; semantic verification receives the complete
selected spans within the configured per-claim context budget. Missing independent
sources or insufficient context remain hard failures, including best-effort output.
Verifier/policy/source/context changes invalidate prior verification reuse. Details,
compatibility limits and regression coverage: [Evidence correctness](evidence-correctness.md).

See the [claim-verification dataset guide](../reference/claim-verifier-datasets.md) for exporting training candidates.
