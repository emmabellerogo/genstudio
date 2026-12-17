# Practical stopping evidence and limits

Updated December 14, 2026 (America/Phoenix) by reading existing metrics, manifests and evaluation records; deployment status updated December 16. No new training, evaluation or tests were run for this document.

## VAE: unchanged selected run 2

The 100-epoch CPU run selected epoch 90 (validation negative ELBO 98.7943), then completed ten epochs without improvement. Its late validation values were near 99 while training loss declined slowly. The saved curve and recognizable reconstructions support a practical plateau under the configuration, not proof of a global optimum.

## DDPM continuation: selected epoch 75, run 4

Emma continued a separate copy of the original epoch-50 run under `artifacts/mnist_ddpm/convergence_check/`, preserving the original registered model. The metric summary records 85 total epochs, `stopped_early=true`, patience 10 and minimum improvement 0.0001; the selected checkpoint is epoch 75, EMA validation MSE 0.021201030293107034. Cumulative recorded training time is 10,706.667 seconds, including the original 50 epochs.

Epoch 85 reached EMA loss 0.0211051281362772, which is 0.000095902 lower than the selected value: below the configured 0.0001 threshold. Therefore “selected epoch 75” means the best checkpoint under the minimum-improvement stopping rule, not the smallest raw loss over all 85 epochs. The unchanged initial config fields alone do not describe the continuation; use the metrics summary, resume settings and epoch-75 artifact manifest together.

This ten-epoch window supports **practical stopping under the chosen criterion**. It does not prove convergence to a global optimum or that the generative distribution stopped changing. Noise MSE is a weak quality proxy; the seeded galleries and independent FID/IS measurements provide additional evidence rather than replacing that limitation.

## Evaluation and deployment identities

| Model identity | Evaluation | Status |
|---|---|---|
| VAE run 2, epoch 90 | FID 21.2520; IS 2.1072 | Unchanged |
| DDPM run 3, epoch 50, hash `157e452049fe9faa74176ea2f935b600e3ddaf3d737efe18ed73948b6a6f5ffa` | FID 5.0869; IS 2.0813 | Historical baseline; superseded by the run-4 hosted gallery |
| Selected DDPM run 4, epoch 75, hash `1b3950ce9a0a36b9fd50ccb7c4881762687ff15eaf95eb0b856f4a837d27e50d` | FID 4.1884; IS 2.0758 | Registered and persisted; December 16 deployed gallery reports 32 run-4 samples and matching stored metrics (not an independent server-file hash) |

Both DDPM evaluations use the same 10,000 official test references, 10,000 generated images, 50-step deterministic DDIM, clipping and EMA. Their comparison keys match. The selected model's lower FID is evidence of improvement under this fixed protocol, not proof of distributional convergence. IS is close and is not digit accuracy.

Emma reported run-4 registration and successful persistence of evaluation `128a9441-5bfa-461d-a0d4-09da17b4d08d`. The original local JSON has null run_id because persistence resolves the registered checkpoint hash; no local JSON edit pretends to be a Supabase export.

## Preserved evidence

- Selected: [curve](assets/ddpm_loss_curve.png), [32 samples](assets/ddpm_samples.png), [trajectory](assets/ddpm_trajectory.png), [evaluation JSON](assets/evaluation_ddpm.json).
- Epoch 50: [curve](assets/ddpm_epoch50_loss_curve.png), [samples](assets/ddpm_epoch50_samples.png), [trajectory](assets/ddpm_epoch50_trajectory.png), [evaluation JSON](assets/evaluation_ddpm_epoch50.json).
- The [matched CPU timing baseline](assets/timing_cpu_per_image_epoch50.json) belongs to epoch-50 run 3. **No matched run-4 timing measurement exists in the inspected evidence.** Do not attach that earlier file to run 4 or label its speed as current selected-model performance.

No further training is automatically required by this evidence review. Final claims must distinguish practical stopping, measured quality, and verified deployment.
