# ADR-0017: Rank finished beams with the current alpha, and lower default alphas

Status: Accepted (v11.1.0)
Date: 2027-01-02

With local text guidance, the score of a beam is a potential that depends on
the current alpha (FR-DEC-10), but FR-DEC-6 freezes the score of a finished
beam. Likelihood terms are negative and alpha decreases, so beams that keep
growing gain an advantage over equally good finished answers. With real GPT-2
this appends unsupported data, such as the year 3042 in the duel.

`rescore_finished_beams` recomputes a finished beam's score at every step from
its stored log-likelihood, length and semantic score, with the alpha of that
step. It adds no model pass and no extraction. It does not apply to the
graph-only path, whose score is an accumulated sum, nor change one-beam search.

A second switch, `persistent_novelty`, was also tried. It kept the novelty
penalty once any word of the candidate was uncovered by the anchor, instead of
looking only at the last word.

Measurements are in the
[evaluation](../evaluation-finished-beams.md). On held-out texts the first
switch raises clean one-sentence answers from 17 to 22 of 24 with the library
defaults, but shortens some answers that need two sentences. Alpha 0.3 to 0.1,
already used by the demos, reaches 22 on its own, and there the switch loses
nothing. Both are therefore the default since 11.1.0. The second
switch did not beat the first and was removed.
The graph-only path keeps the prototype's alphas and frozen scores, since it
was not measured and must stay comparable with the prototype. The maintainer
approved this change to FR-DEC-4 and FR-DEC-6. It does not improve evidence
retrieval, so wrong-fact answers remain.
