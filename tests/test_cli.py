import json

from volsurface_net.cli import main


def test_cli_end_to_end_offline(tmp_path):
    data, docs = str(tmp_path / "data"), str(tmp_path / "docs")
    main(["--data-dir", data, "--docs-dir", docs, "synth", "--days", "200"])
    main(["--data-dir", data, "--docs-dir", docs, "train", "--epochs", "2"])
    main(["--data-dir", data, "--docs-dir", docs, "evaluate"])
    res = json.loads((tmp_path / "docs" / "results.json").read_text())
    assert {"persistence", "pca_var", "ssvi_ar", "cnn", "cnn_arb", "ssvi_mlp"} <= set(res)
    for name in ("surface_3d.png", "forecast_vs_actual.png", "error_by_bucket.png", "factors.png"):
        assert (tmp_path / "docs" / name).stat().st_size > 10_000
