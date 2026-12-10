import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phase1.detection_ece import collect_scores_labels, ece_bins
from phase2.qat_w4a32_quant import quantize_weights_to_4bit as legacy_engine_quantize
from phase2.phase2_gat_w4a32_v22 import (
    _ConvWithFakeQuantWeight,
    _FrozenDetectorTeacher,
    _selfkd_feat_loss,
    quantize_weights_to_4bit,
    wrap_convs_with_fake_quant,
)
from phase2.v21_rounding_fixes import (
    _crop,
    calib_paths,
    capture_layer_inputs,
)


ROOT = Path(__file__).resolve().parents[1]


class Conv(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        return self.conv(x)


class DetectionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.cv = Conv()

    def forward(self, x):
        return self.cv(x)


class TinyDetectionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.ModuleList([Conv(3, 1), Conv(), DetectionHead()])

    def forward(self, x):
        for layer in self.model:
            x = layer(x)
        return x


class TinyTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.ModuleList([nn.BatchNorm2d(1)])

    def forward(self, x):
        return self.model[0](x)


class ResearchSanityTests(unittest.TestCase):
    def test_w4_w8_codes_and_number_of_levels(self):
        for bits, low, high in ((4, -8, 7), (8, -128, 127)):
            codes = torch.arange(low, high + 1, dtype=torch.float32).reshape(1, 1, 1, -1)
            actual = quantize_weights_to_4bit(
                codes, torch.zeros(1, 1, 1, 1), bits=bits,
                scale=torch.ones(1, 1, 1, 1))
            self.assertTrue(torch.equal(actual, codes))
            self.assertEqual(torch.unique(actual).numel(), 2 ** bits)

    def test_correct_ste_clips_forward_and_blocks_out_of_range_gradient(self):
        weights = torch.tensor([[[[-9.0, -7.0, 0.0, 7.0, 9.0]]]], requires_grad=True)
        quantized = quantize_weights_to_4bit(
            weights, torch.zeros(1, 1, 1, 1), bits=4,
            scale=torch.ones(1, 1, 1, 1))
        self.assertEqual(quantized.flatten().tolist(), [-8.0, -7.0, 0.0, 7.0, 7.0])
        quantized.sum().backward()
        self.assertTrue(torch.equal(weights.grad.flatten(), torch.tensor([0., 1., 1., 0., 0.])))
        self.assertTrue(torch.isfinite(weights.grad).all())

    def test_pilot_engine_quantizer_has_quantized_forward_and_finite_ste_gradient(self):
        weights = torch.tensor([[[[-0.41, -0.22, 0.19, 0.32]]]], requires_grad=True)
        quantized = legacy_engine_quantize(weights, torch.zeros(1, 1, 1, 1))
        self.assertFalse(torch.equal(quantized, weights))
        self.assertTrue(torch.isfinite(quantized).all())
        quantized.square().sum().backward()
        self.assertIsNotNone(weights.grad)
        self.assertTrue(torch.isfinite(weights.grad).all())
        self.assertGreater(float(weights.grad.abs().sum()), 0.0)

    def test_legacy_ste_is_unquantized_and_has_no_weight_gradient_at_fixed_scale(self):
        weights = torch.tensor([[[[-1.2, -0.2, 0.4, 1.3]]]], requires_grad=True)
        legacy = quantize_weights_to_4bit(
            weights, torch.zeros(1, 1, 1, 1), bits=4, ste="legacy",
            scale=torch.ones(1, 1, 1, 1))
        self.assertTrue(torch.equal(legacy, weights))
        legacy.sum().backward()
        self.assertTrue(torch.equal(weights.grad, torch.zeros_like(weights)))

    def test_zero_channel_is_finite(self):
        weights = torch.zeros(2, 1, 1, 4, requires_grad=True)
        result = quantize_weights_to_4bit(weights, torch.zeros(2, 1, 1, 1), bits=4)
        result.sum().backward()
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(torch.isfinite(weights.grad).all())
        self.assertTrue(torch.equal(result, torch.zeros_like(result)))

    def test_wrapped_convolution_matches_fixed_weight_fake_quant(self):
        torch.manual_seed(7)
        conv = nn.Conv2d(1, 2, 3, padding=1, bias=True)
        wrapped = _ConvWithFakeQuantWeight(copy.deepcopy(conv), bits=4).eval()
        inputs = torch.randn(2, 1, 7, 7)
        with torch.no_grad():
            qweight = quantize_weights_to_4bit(
                conv.weight.float(), torch.zeros(2, 1, 1, 1), bits=4)
            expected = F.conv2d(inputs, qweight, conv.bias, padding=1)
            actual = wrapped(inputs)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-6))

    def test_checkpoint_uses_materialized_weights_without_requantizing(self):
        torch.manual_seed(8)
        wrapped = _ConvWithFakeQuantWeight(
            nn.Conv2d(1, 2, 1, bias=False), bits=4)
        with torch.no_grad():
            weight = wrapped.original_conv.weight
            scale = weight.abs().amax(dim=(1, 2, 3), keepdim=True) / 7
            weight.copy_(quantize_weights_to_4bit(
                weight.float(), wrapped.grid_shift.float(), bits=4, scale=scale))
        wrapped._quantized_checkpoint = True
        wrapped.half().float().eval()
        inputs = torch.randn(1, 1, 8, 8)
        with torch.no_grad():
            expected = F.conv2d(inputs, wrapped.original_conv.weight)
            actual = wrapped(inputs)
        self.assertTrue(torch.equal(actual, expected))

        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "qat.pt"
            torch.save(wrapped, checkpoint)
            restored = torch.load(checkpoint, weights_only=False).eval()
            with torch.no_grad():
                after_reload = restored(inputs)
        self.assertTrue(torch.equal(after_reload, expected))

        wrapped.train()
        self.assertTrue(wrapped.training)
        self.assertTrue(wrapped._quantized_checkpoint)
        with torch.no_grad():
            training_weight = quantize_weights_to_4bit(
                wrapped.original_conv.weight.float(), wrapped.grid_shift.float(), bits=4)
            expected_training = F.conv2d(inputs, training_weight)
            actual_training = wrapped(inputs)
        self.assertTrue(torch.equal(actual_training, expected_training))

    def test_safety_precision_is_assigned_only_to_requested_target_layer(self):
        model = TinyDetectionModel()
        count = wrap_convs_with_fake_quant(
            model, bits=4, safety_layers=frozenset({"model.1"}), safety_bits=8)
        self.assertEqual(count, 1)
        self.assertEqual(model.model[1].conv.bits, 8)
        self.assertIsInstance(model.model[0].conv, nn.Conv2d)
        self.assertIsInstance(model.model[2].cv.conv, nn.Conv2d)

    def test_frozen_teacher_stays_eval_and_batchnorm_does_not_update(self):
        teacher = _FrozenDetectorTeacher(TinyTeacher())

        class Student(nn.Module):
            def __init__(self, frozen_teacher):
                super().__init__()
                self.teacher = frozen_teacher
                self.student_weight = nn.Parameter(torch.tensor(1.0))

        student = Student(teacher)
        student.train()
        self.assertFalse(teacher.training)
        self.assertFalse(teacher.detector.training)
        self.assertFalse(teacher.detector.model[0].training)
        trainable_ids = {id(p) for p in student.parameters() if p.requires_grad}
        self.assertFalse(any(id(p) in trainable_ids for p in teacher.parameters()))
        before = teacher.detector.model[0].running_mean.clone()
        with torch.no_grad():
            teacher(torch.full((4, 1, 2, 2), 5.0))
        self.assertTrue(torch.equal(before, teacher.detector.model[0].running_mean))

    def test_self_kd_feature_loss_has_finite_student_gradient(self):
        student = torch.randn(2, 3, 4, 4, requires_grad=True)
        teacher = torch.randn_like(student)
        loss = _selfkd_feat_loss(student, teacher)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(student.grad)
        self.assertGreater(float(student.grad.abs().sum()), 0.0)

    def test_calibration_path_uses_yaml_dataset_root_and_is_seeded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images = root / "dataset" / "images" / "train"
            images.mkdir(parents=True)
            for index in range(4):
                self.assertTrue(cv2.imwrite(
                    str(images / f"{index}.jpg"), np.zeros((8, 8, 3), dtype=np.uint8)))
            yaml_file = root / "dataset.yaml"
            yaml_file.write_text(
                f"path: {root / 'dataset'}\ntrain: images/train\n", encoding="utf-8")
            args = SimpleNamespace(data=str(yaml_file), calib_dir="", calib_n=4)
            first = calib_paths(args, seed=3)
            second = calib_paths(args, seed=3)
            self.assertEqual(first, second)
            self.assertEqual(len(first), 4)
            self.assertTrue(all(Path(item).is_file() for item in first))

    def test_activation_capture_hooks_the_copied_model_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = []
            for index in range(2):
                path = Path(temporary) / f"{index}.jpg"
                cv2.imwrite(str(path), np.full((16, 16, 3), 127, dtype=np.uint8))
                paths.append(str(path))
            capture_model = TinyDetectionModel().eval()
            activations = capture_layer_inputs(
                capture_model, "model.0", paths, crop=8, seed=2, device="cpu", micro=1)
            self.assertEqual(tuple(activations.shape), (2, 3, 8, 8))
            self.assertEqual(activations.dtype, torch.float16)
            self.assertEqual(len(capture_model.model[0].conv._forward_hooks), 0)

    def test_crop_is_reproducible_for_same_seed(self):
        values = torch.arange(2 * 3 * 20 * 20, dtype=torch.float32).reshape(2, 3, 20, 20)
        first = _crop(values, crop=8, idx=4, seed=11, name="model.3")
        second = _crop(values, crop=8, idx=4, seed=11, name="model.3")
        self.assertTrue(torch.equal(first, second))

    def test_launcher_dry_run_keeps_b0_distillation_off(self):
        result = subprocess.run(
            ["bash", "phase2/run_v22.sh", "1", "B0", "--dry-run"],
            cwd=ROOT, check=True, capture_output=True, text=True)
        self.assertIn("CONFIG arm=B0 seed=1 self_kd=off", result.stdout)
        self.assertIn("--self-kd off", result.stdout)
        self.assertNotIn("--self-kd on", result.stdout)
        self.assertNotIn("--self-kd-teacher", result.stdout)

    def test_launcher_dry_run_keeps_b_distillation_on(self):
        result = subprocess.run(
            ["bash", "phase2/run_v22.sh", "1", "B", "--dry-run"],
            cwd=ROOT, check=True, capture_output=True, text=True)
        self.assertIn("CONFIG arm=B seed=1 self_kd=on", result.stdout)
        self.assertIn("--self-kd on", result.stdout)
        self.assertIn("--safety-bits 8", result.stdout)

    def test_ece_bins_and_empty_input(self):
        ece, rows, count = ece_bins(
            np.asarray([0.1, 0.2, 0.9]), np.asarray([0, 1, 1]), bin_count=2)
        self.assertAlmostEqual(ece, 0.2666666667, places=7)
        self.assertEqual(count, 3)
        self.assertEqual([row[3] for row in rows], [2, 1])
        empty_ece, empty_rows, empty_count = ece_bins(
            np.asarray([]), np.asarray([]), bin_count=2)
        self.assertEqual(empty_ece, 0.0)
        self.assertEqual(empty_count, 0)
        self.assertEqual([row[3] for row in empty_rows], [0, 0])

    def test_cocoeval_detection_matches_are_not_duplicated_by_area_ranges(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ground_truth = root / "gt.json"
            detections = root / "detections.json"
            ground_truth.write_text(json.dumps({
                "info": {},
                "licenses": [],
                "images": [{"id": 1, "width": 32, "height": 32, "file_name": "1.jpg"}],
                "categories": [{"id": 1, "name": "object"}],
                "annotations": [{
                    "id": 1, "image_id": 1, "category_id": 1,
                    "bbox": [2, 2, 10, 10], "area": 100, "iscrowd": 0,
                }],
            }), encoding="utf-8")
            detections.write_text(json.dumps([
                {"image_id": 1, "category_id": 1, "bbox": [2, 2, 10, 10], "score": 0.9},
                {"image_id": 1, "category_id": 1, "bbox": [18, 18, 8, 8], "score": 0.8},
            ]), encoding="utf-8")
            scores, matches, _ = collect_scores_labels(
                str(ground_truth), str(detections), iou_thr=0.5, max_dets=1000)
            self.assertEqual(len(scores), 2)
            self.assertEqual(int(matches.sum()), 1)
            self.assertTrue(np.all(scores <= 1.0))


if __name__ == "__main__":
    unittest.main()
