# Existing convergence evidence and the remaining limit

Prepared by code/artifact inspection only. No new training or tests were run.

## VAE

The 100-epoch CPU run selected epoch 90 (validation negative ELBO 98.7943),
then completed ten epochs without improvement. Its late validation values were
near 99 while training loss continued to decline slowly. Together with the
recognizable samples/reconstructions, this supports a practical plateau under
the selected configuration, not a proof of a global optimum.

## DDPM

The fixed-seed validation EMA noise MSE fell from 0.0403025 at epoch 1 to
0.0215741 at epoch 50. Late changes are small: epoch 40 was 0.0218240 (about
1.15% higher than epoch 50), and epoch 45 was 0.0216870 (about 0.52% higher).
These observations support diminishing loss improvement. The selected checkpoint
is nevertheless the final one, so an early-stopping plateau has not been shown.
Noise MSE alone is not a sufficient measure of generative quality.

The existing 32-sample gallery and 50-step DDIM trajectory demonstrate useful
sampling, and final FID/IS describe the selected checkpoint. A single final
checkpoint does not establish that the sample distribution had stopped improving.
Keep this limit in the report; do not replace it with an unsupported claim that
50 epochs means convergence.

## Smallest additional evidence if the student pursues the convergence Target

Preserve the exact registered/deployed checkpoint and its final results. If a
continuation is chosen, resume a COPY of the run for a short additional window
(e.g. ten epochs) and compare fixed-seed galleries and validation history. Do not
resume into the original registered checkpoint directory: that could change its
hash and break reproducibility. The training script's resume/run-directory
behavior must be checked before supplying the student an exact continuation
command. No such continuation has been run here.

Decide whether to continue based on observed loss and sample changes; there is
no guaranteed epoch count. If a new model is selected for serving, it needs its
own registration, evaluation and deployment evidence. Keep the current final
model/results until the student explicitly chooses that work.
