# ADR-0017: Rank finished beams with the current alpha

Status: Proposed (experiment; both switches default to off)
Date: 2027-01-01

With local text guidance, the score of a beam is a potential that depends on
the current alpha (FR-DEC-10), but FR-DEC-6 freezes the score of a finished
beam. Likelihood terms are negative and alpha decreases, so beams that keep
growing gain an advantage over equally good finished answers. With real GPT-2
this appends unsupported data, such as the year 3042 in the duel.

`rescore_finished_beams` recomputes a finished beam's score at every step from
its stored log-likelihood, length and semantic score, with the alpha of that
step. It adds no model pass and no extraction. It does not apply to the
graph-only path, whose score is an accumulated sum, nor change one-beam search.

`persistent_novelty` keeps the novelty penalty once any word of the candidate
is uncovered by the anchor, instead of looking only at the last word.

Measurements are in the
[evaluation](../evaluation-finished-beams.md). They support making the first
switch the default in a new version. They do not yet support the second:
alone it is unreliable, and answers that need two sentences were not tested.
Adopting either changes FR-DEC-6 or FR-DEC-10 and needs the maintainer's
approval. Neither improves evidence retrieval, so wrong-fact answers remain.
