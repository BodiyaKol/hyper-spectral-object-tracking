import importlib.util
import json
from pathlib import Path

from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "cnn-adapter" / "plot_universal_results.py"
SENSORS = ("VIS", "NIR", "RedNIR")


def _load_script():
	spec = importlib.util.spec_from_file_location("plot_universal_results", SCRIPT)
	module = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(module)
	return module


def _metrics(auc, frames=(1380, 840, 584)):
	per_sensor = {
		sensor: {"AUC": auc, "DP@20": auc + 0.1, "mean_IoU": auc, "frames": count}
		for sensor, count in zip(SENSORS, frames)
	}
	return {
		"per_sensor": per_sensor,
		"overall": {"AUC": auc, "DP@20": auc + 0.1, "mean_IoU": auc, "frames": sum(frames)},
	}


def _write_inputs(tmp_path):
	aucs = [0.70, 0.80, 0.75]
	history = [
		{"epoch": index + 1, "mean_loss": 0.9 - 0.1 * index, "complete": True, "validation": _metrics(auc)}
		for index, auc in enumerate(aucs)
	]
	history.append({"epoch": 4, "mean_loss": 0.5, "complete": False, "validation": None})
	history_path = tmp_path / "training_history.json"
	metrics_path = tmp_path / "metrics.json"
	history_path.write_text(json.dumps(history), encoding="utf-8")
	metrics_path.write_text(json.dumps(_metrics(0.80)), encoding="utf-8")
	return history_path, metrics_path


def test_best_epoch_is_highest_overall_auc_and_skips_unvalidated(tmp_path):
	module = _load_script()
	history_path, _ = _write_inputs(tmp_path)

	history = module.load_history(history_path)

	assert [entry["epoch"] for entry in history] == [1, 2, 3]
	assert module.best_epoch(history)["epoch"] == 2


def test_main_writes_both_figures(tmp_path):
	module = _load_script()
	history_path, metrics_path = _write_inputs(tmp_path)
	out_dir = tmp_path / "photos"

	paths = module.main(
		["--history", str(history_path), "--metrics", str(metrics_path), "--out-dir", str(out_dir)]
	)

	assert [path.name for path in paths] == [
		"universal_training_curves.png",
		"universal_per_sensor_metrics.png",
	]
	for path in paths:
		with Image.open(path) as image:
			assert image.width > 1000 and image.height > 500
