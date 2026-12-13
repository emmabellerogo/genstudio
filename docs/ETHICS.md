# Ethics: harms, safeguards and stewardship

> Prepared with AI assistance. Implemented safeguards are distinguished from proposals; see [AI-use documentation](AI_USE_DOCUMENTATION.md). The reflection states a project-level ethical argument, not a personal testimony.

## The harm: forged handwritten figures passed off as genuine

Someone uses generated digits to alter a figure on a scanned or photographed
record, such as a payment amount, a quantity on a delivery slip or a mark on an
exam sheet, and presents it as written by the original author. The person who is
charged, shorted or misgraded bears the harm, and may be suspected of the change.

**How realistic is it here?** Limited. The models make 28x28 grayscale digits and
cannot be asked for a chosen digit, although someone could generate many and pick
one. They do not imitate a particular writer. Cut-and-paste editing is easier. The
concern is that the same service pattern, with a larger conditional model, would
make this much more practical, so safeguards should be designed now.

**A related harm from the safeguard itself: false assurance.** A reader may take a
valid signature to mean "this is true", or a missing manifest to mean "a human
made this". Neither follows.

## Technical mitigations and their limits

| Mitigation | Status | What it helps with | Limit |
|---|---|---|---|
| Ed25519-signed manifest per served sample | Implemented | Detects changes to the recorded claims or to the exact PNG bytes | Screenshot, crop or re-save breaks the link; a leaked key or compromised server can sign anything; trust depends on getting the public key independently |
| Audit log keyed by `sample_id`, with image hash | Implemented | Lets a holder of the original file and id check it against the record | Exact bytes only; no similarity search; database operators can delete rows |
| Store hashes and small previews, not full images | Implemented | Limits what the log exposes | Previews are often recognisable and publicly readable; not anonymisation |
| Batch and step limits, one generation at a time | Implemented | Bounds load per request | **Not** authentication or rate limiting; bulk generation over time is possible |
| Invisible watermark in the pixels | **Not implemented** | Could survive the loss of metadata | Fragile to cropping, resizing, re-encoding and deliberate removal; very little room in 28x28 grayscale; can give false positives and negatives; absent from copies of the model run elsewhere |
| Visible label on images | **Not implemented** | Tells an honest viewer it is synthetic | Trivially cropped out |
| Embedded, standards-compliant content credentials (C2PA) | **Not implemented** | Would let standard tools read provenance | Metadata can be stripped; shows who asserted what, not that it is true |
| Authentication and per-user rate limits | **Not implemented** | Accountability and slower mass production | Accounts can be faked; adds personal data to protect |

No single measure stops a determined forger. Provenance helps honest users show
where content came from; it cannot force dishonest users to keep it.

## "C2PA-style" is not C2PA compliance

| Aspect | GenStudio's manifest | C2PA specification (summary; check against the current text) |
|---|---|---|
| Format | Custom canonical JSON | Defined manifest store with claims and assertions in JUMBF boxes |
| Signature | Raw Ed25519 over that JSON | COSE signature with an X.509 certificate chain |
| Trust | The verifier supplies a public key it already trusts | Trust lists of certificate authorities |
| Binding to the image | Hash of the whole PNG; manifest kept in a database | Defined content bindings; manifest usually embedded or referenced |
| Time | Server's own clock | Trusted timestamps supported |
| Tooling | This repository's verifier only | Interoperable C2PA validators |

"Style" means the idea is borrowed: signed claims about how content was made. No
C2PA conformance is claimed. Even full compliance would not prove that the claims
are true. Details of what a successful check does and does not show are in the
[README](../README.md#what-it-does-and-does-not-prove).

## Governance mitigations (proposed; none is in place)

1. **Named owner** accountable for the deployed service, with a contact address
   for reports.
2. **Acceptable-use policy** forbidding presentation of outputs as genuine
   handwriting or records.
3. **Release review** before deploying a new model: intended use, evaluation,
   foreseeable misuse; a larger or conditional model gets a fresh review.
4. **Access control** matched to capability: authentication and quotas before
   anything more capable than this is public.
5. **Key custody:** private key only in the host's secret store, rotation
   schedule, published public keys including retired ones, a plan for compromise.
6. **Retention and deletion:** how long audit rows and previews are kept, who may
   delete them, and a record when that happens.
7. **Disclosure and contest:** label outputs as synthetic, explain what
   verification means, and give affected people a way to challenge a claim.
8. **Human judgement:** no decision about a person should rest on the presence or
   absence of a manifest.

## Stewardship: a Christian-worldview reflection

Ephesians 4:25, English Standard Version (as supplied in the assignment brief):

> “Therefore, having put away falsehood, let each one of you speak the truth with his neighbor.”

The verse gives a reason as well as a command: truthfulness is owed because
people belong to one another. A generative system can make things that look like
someone's testimony when no one wrote them. Seen this way, a forged figure is more
than a broken rule; it damages the trust a neighbour depends on.

Stewardship means that what we are able to build is entrusted to us and we answer
for its use, including use we could foresee and did not intend. For this project
that suggests:

- **Say plainly what things are.** Outputs are synthetic. The manifest is
  C2PA-style, not C2PA. Unfinished checks are reported as unfinished.
- **Do not overstate a safeguard.** Calling a signature proof of truth would
  itself mislead.
- **Care for the person affected**, who may never use the service: keep as little
  data as needed and give them a way to object.
- **Accept limits.** Sometimes the responsible choice is to restrict access or
  not release a capability.

These concerns are not unique to Christians. People of other convictions can
share the duties of honesty and care, and a shared policy should be explained in
terms they can engage with.

Applied to GenStudio, truthful stewardship requires describing outputs as synthetic, reporting the limits of exact-byte verification, and avoiding claims that a valid signature establishes truth. Those duties extend to people affected by misuse, not only users of the service.
