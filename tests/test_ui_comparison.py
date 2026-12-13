"""No Streamlit runtime, model inference or database needed."""
from ui.comparison import comparison_rows, timing_rows


def test_comparison_never_fills_missing_metrics_or_protocol():
    runs = [
        {"run_id": 2, "model_family": "vae", "configured_for_serving": True,
         "fid": {"status": "not evaluated"}, "evaluation": None},
        {"run_id": 1, "model_family": "vae", "configured_for_serving": False,
         "fid": {"status": "evaluated", "value": 123}},
    ]
    rows = comparison_rows(runs)
    assert len(rows) == 1
    assert rows[0]["FID ↓ [95% interval]"] == "Not evaluated"
    assert rows[0]["Sampler"] == "Protocol unavailable"
    assert rows[0]["Generated / real"] == "Unknown"
    assert timing_rows(runs) == []


def test_comparison_uses_stored_values_and_records_timing_conditions():
    run = {"run_id": 3, "model_family": "ddpm", "configured_for_serving": True,
           "fid": {"status": "evaluated", "value": 5.08689, "ci_low": 4.8134, "ci_high": 5.3604},
           "inception_score": {"status": "evaluated", "value": 2.08134},
           "evaluation": {"n_generated": 10000, "n_reference": 10000,
                          "sampler": {"label": "DDPM-trained, 50-step DDIM"},
                          "timing": {"conditions": {"platform": "Darwin arm64", "device": "cpu",
                                                     "mode": "per_image", "n_images": 8,
                                                     "repeats": 3, "warmup": 1},
                                     "model": {"generation_plus_png": {"ms_per_image": 246.0952,
                                                                         "images_per_second": 4.06347}}}}}
    row = comparison_rows([run])[0]
    assert row["Generated / real"] == "10000 / 10000"
    assert row["FID ↓ [95% interval]"] == "5.0869 [4.8134, 5.3604]"
    assert "DDIM" in row["Sampler"]
    timing = timing_rows([run])[0]
    assert timing["Platform / device"] == "Darwin arm64 / cpu"
    assert timing["Mode"] == "per_image"
    assert timing["Trials / warmups"] == "3 / 1"
    assert timing["Generation + PNG ms/image"] == "246.095"
