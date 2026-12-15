import importlib.util
import json
from pathlib import Path

from PIL import Image

from hsi_tracking.evaluation import calculate_auc, calculate_iou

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


MINI_SCRIPT = SCRIPT.parent / "plot_mini_vs_universal.py"


def _write_run(path, ious, errors):
	path.parent.mkdir(parents=True, exist_ok=True)
	lines = ["frame,x,y,width,height,iou,center_error"]
	lines += [f"{i},0,0,1,1,{iou},{err}" for i, (iou, err) in enumerate(zip(ious, errors), start=1)]
	path.write_text("\n".join(lines), encoding="utf-8")


def test_mini_vs_universal_writes_four_figures_and_matches_project_auc(tmp_path):
	spec = importlib.util.spec_from_file_location("plot_mini_vs_universal", MINI_SCRIPT)
	module = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(module)
	ious, errors = [1.0, 0.5, 0.0], [0.0, 10.0, 100.0]
	for run in ("test_untrained", "test_trained"):
		_write_run(tmp_path / "mini" / run / "predictions.csv", ious, errors)
	for run in ("untrained", "trained"):
		_write_run(tmp_path / "universal" / f"predictions_{run}.csv", ious, errors)
	history_path, _ = _write_inputs(tmp_path)

	paths = module.main([
		"--mini-dir", str(tmp_path / "mini"), "--universal-dir", str(tmp_path / "universal"),
		"--history", str(history_path), "--out-dir", str(tmp_path / "out"),
	])

	assert len(paths) == 4 and all(path.is_file() for path in paths)
	scores = module.summary(module.read_run(tmp_path / "universal" / "predictions_trained.csv"))
	assert scores["DP@20"] == 2 / 3
	gt = [[0, 0, 10, 10]] * 3
	predicted = [[0, 0, 10, 10], [0, 0, 10, 5], [100, 100, 10, 10]]
	assert [calculate_iou(g, b) for g, b in zip(gt, predicted)] == ious
	assert abs(scores["AUC"] - calculate_auc(gt, predicted)) < 1e-9
