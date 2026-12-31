import argparse
import itertools
import logging
import math
import random
import tempfile
import typing
import unittest
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock
from unittest.mock import mock_open
from unittest.mock import patch

import torch
from torchvision.ops import DropBlock2d
from torchvision.ops import StochasticDepth

from birder.common import cli
from birder.common import fs_ops
from birder.common import fsdp_utils
from birder.common import lib
from birder.common import masking
from birder.common import training_cli
from birder.common import training_utils
from birder.common.lib import env_bool
from birder.conf import settings
from birder.net.base import SignatureType
from birder.net.detection.base import DetectionSignatureType
from birder.net.resnext import ResNeXt
from birder.net.vit import ViT
from birder.scheduler.cooldown import CooldownLR

logging.disable(logging.CRITICAL)


class TestLib(unittest.TestCase):
    def test_lib(self) -> None:
        # Signature components
        signature: SignatureType = {
            "inputs": [{"data_shape": [0, 3, 224, 224]}],
            "outputs": [{"data_shape": [0, 371]}],
        }
        detection_signature: DetectionSignatureType = {
            "dynamic": False,
            "inputs": [{"data_shape": [0, 3, 640, 640]}],
            "outputs": ([{"boxes": [0, 4], "labels": [0], "scores": [0]}], {}),
            "num_labels": 91,
        }
        self.assertEqual(lib.get_size_from_signature(signature), (224, 224))
        self.assertEqual(lib.get_size_from_signature(detection_signature), (640, 640))
        self.assertEqual(lib.get_channels_from_signature(signature), 3)
        self.assertEqual(lib.get_channels_from_signature(detection_signature), 3)
        self.assertEqual(lib.get_num_labels_from_signature(signature), 371)
        self.assertEqual(lib.get_num_labels_from_signature(detection_signature), 91)

        # Network name
        net_name = lib.get_network_name("net")
        self.assertEqual(net_name, "net")

        net_name = lib.get_network_name("net_1_25")
        self.assertEqual(net_name, "net_1_25")

        net_name = lib.get_network_name("net", tag="exp")
        self.assertEqual(net_name, "net_exp")

        net_name = lib.get_network_name("net", tag="exp")
        self.assertEqual(net_name, "net_exp")

        # MIM network name
        net_name = lib.get_mim_network_name("net", encoder="encoder", tag="exp")
        self.assertEqual(net_name, "net_encoder_exp")

        # Detection network name
        net_name = lib.get_detection_network_name("net", backbone="back", tag="exp", backbone_tag=None)
        self.assertEqual(net_name, "net_exp_back")

        # Label from path
        label = lib.get_label_from_path("data/validation/Barn owl/000001.jpeg")
        self.assertEqual(label, "Barn owl")

        label = lib.get_label_from_path(
            "data/validation/Aves/Barn owl/000001.jpeg", hierarchical=True, root="data/validation"
        )
        self.assertEqual(label, "Aves_Barn owl")

        # Class list follows the assigned indices, regardless of insertion order
        class_to_index = {"third": 2, "first": 0, "second": 1}
        self.assertEqual(lib.class_list_from_class_to_idx(class_to_index), ["first", "second", "third"])

        # Detection class to index (background index)
        detection_class_to_index = lib.detection_class_to_idx({"first": 0, "second": 1})
        self.assertEqual(detection_class_to_index["first"], 1)
        self.assertEqual(detection_class_to_index["second"], 2)


class TestCLI(unittest.TestCase):
    def test_cli(self) -> None:
        m = mock_open(read_data=b"test data")
        with patch("builtins.open", m):
            hex_digest = cli.calc_sha256("some_file.tar.gz")
            m.assert_called_with("some_file.tar.gz", "rb")
            self.assertEqual(hex_digest, "916f0027a575074ce72a331777c3478d6513f786a591bd892da1a577bf2335f9")

    def test_parse_size(self) -> None:
        self.assertIsNone(cli.parse_size(None))
        self.assertEqual(cli.parse_size(224), (224, 224))
        self.assertEqual(cli.parse_size([224]), (224, 224))
        self.assertEqual(cli.parse_size((224, 256)), (224, 256))
        with self.assertRaises(ValueError):
            cli.parse_size([1, 2, 3])

    def test_flexible_dict_action(self) -> None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--opts", action=cli.FlexibleDictAction)
        args = parser.parse_args(["--opts", '{"a": 1}', "--opts", "b=2,c=three"])
        self.assertEqual(args.opts["a"], 1)
        self.assertEqual(args.opts["b"], 2)
        self.assertEqual(args.opts["c"], "three")

    @unittest.skipUnless(env_bool("NETWORK_TESTS"), "Avoid tests that require network access")
    def test_download_file(self) -> None:
        with tempfile.NamedTemporaryFile() as f:
            cli.download_file(
                "wget https://huggingface.co/spaces/birder-project/README/resolve/main/img_001.jpeg", f.name
            )


class TestFSOps(unittest.TestCase):
    @staticmethod
    def _checkpoint_path(name: str, mtime: float) -> Mock:
        path = Mock()
        path.name = name
        path.stat.return_value.st_mtime = mtime
        return path

    def test_fs_ops(self) -> None:
        # Test model paths
        path = fs_ops.model_path("net", states=True)
        self.assertEqual(path, settings.MODELS_DIR.joinpath("net_states.pt"))

        path = fs_ops.model_path("net")
        self.assertEqual(path, settings.MODELS_DIR.joinpath("net.pt"))

        path = fs_ops.model_path("net", quantized=True)
        self.assertEqual(path, settings.MODELS_DIR.joinpath("net_quantized.pt"))

        path = fs_ops.model_path("net", pts=True)
        self.assertEqual(path, settings.MODELS_DIR.joinpath("net.pts"))

        path = fs_ops.model_path("net", lite=True)
        self.assertEqual(path, settings.MODELS_DIR.joinpath("net.ptl"))

        path = fs_ops.model_path("net", pt2=True)
        self.assertEqual(path, settings.MODELS_DIR.joinpath("net.pt2"))

        path = fs_ops.model_path("net", trt=True)
        self.assertEqual(path, settings.MODELS_DIR.joinpath("net.trt.pt2"))

        path = fs_ops.model_path("net", st=True)
        self.assertEqual(path, settings.MODELS_DIR.joinpath("net.safetensors"))

        path = fs_ops.model_path("net", epoch=17)
        self.assertEqual(path, settings.MODELS_DIR.joinpath("net_17.pt"))

    def test_list_checkpoints(self) -> None:
        checkpoint_0 = self._checkpoint_path("net_0.pt", 0.0)
        checkpoint_1 = self._checkpoint_path("net_1.pt", 40.0)
        checkpoint_2 = self._checkpoint_path("net_2.pt", 20.0)
        checkpoint_3 = self._checkpoint_path("net_3.pt", 30.0)
        other_checkpoint = self._checkpoint_path("net_experiment_4.pt", 10.0)
        models_dir = Mock()
        models_dir.joinpath.side_effect = Path("models").joinpath
        models_dir.glob.return_value = iter([checkpoint_0, checkpoint_1, checkpoint_2, checkpoint_3, other_checkpoint])

        with patch.object(settings, "MODELS_DIR", models_dir):
            checkpoint_paths = fs_ops.list_checkpoints("net")

        self.assertEqual(checkpoint_paths, [checkpoint_2, checkpoint_3, checkpoint_1])
        models_dir.glob.assert_called_once_with("net_*[0-9].pt")

        state_1 = self._checkpoint_path("net_1_states.pt", 20.0)
        state_2 = self._checkpoint_path("net_2_states.pt", 10.0)
        models_dir.reset_mock()
        models_dir.joinpath.side_effect = Path("models").joinpath
        models_dir.glob.return_value = iter([state_1, state_2])

        with patch.object(settings, "MODELS_DIR", models_dir):
            state_paths = fs_ops.list_checkpoints("net", states=True)

        self.assertEqual(state_paths, [state_2, state_1])
        models_dir.glob.assert_called_once_with("net_*[0-9]_states.pt")


class TestTrainingUtils(unittest.TestCase):
    def test_misc(self) -> None:
        self.assertFalse(training_utils.is_dist_available_and_initialized())
        self.assertRegex(training_utils.training_log_name("something", torch.device("cpu")), "something__")

        # Logging context manager
        logger = logging.getLogger("birder")
        new_handler = logging.NullHandler()
        logger.addHandler(new_handler)
        last_handler = logging.NullHandler()
        logger.addHandler(last_handler)
        num_handlers = len(logger.handlers)
        original_handlers = list(logger.handlers)

        # Known handler
        with training_utils.single_handler_logging(logger, new_handler) as log:
            self.assertEqual(len(log.handlers), 1)
            log.debug("Sanity check, will not be shown")

        self.assertEqual(len(logger.handlers), num_handlers)
        self.assertEqual(original_handlers, logger.handlers)  # Verify handler order

        # Unknown handler
        unknown_handler = logging.NullHandler()
        with training_utils.single_handler_logging(logger, unknown_handler) as log:
            self.assertEqual(len(log.handlers), 1)
            log.debug("Sanity check, will not be shown")

        self.assertEqual(len(logger.handlers), num_handlers)
        self.assertEqual(original_handlers, logger.handlers)  # Verify handler order

        # Disabled
        with training_utils.single_handler_logging(logger, new_handler, enabled=False) as log:
            self.assertEqual(len(log.handlers), num_handlers)
            log.debug("Sanity check, will not be shown")

        self.assertEqual(len(logger.handlers), num_handlers)
        self.assertEqual(original_handlers, logger.handlers)  # Verify handler order

    def test_normalize_stop_epoch(self) -> None:
        self.assertEqual(training_utils.normalize_stop_epoch(101, None), 101)
        self.assertEqual(training_utils.normalize_stop_epoch(101, 40), 41)

    def test_make_training_args_payload(self) -> None:
        args = argparse.Namespace(network="tiny-net", epochs=3, custom_value=17)
        payload = training_utils.make_training_args_payload(args)
        self.assertEqual(payload["network"], "tiny-net")
        self.assertEqual(payload["epochs"], 3)
        self.assertEqual(payload["custom_value"], 17)
        self.assertEqual(payload["pytorch_version"], torch.__version__)
        self.assertIn("birder_version", payload)
        self.assertIsInstance(payload["cmdline"], str)

    def test_group_by_regex(self) -> None:
        layer_names = [
            "pos_embed",
            "pos_embed_win",
            "stem.proj.weight",
            "stem.proj.bias",
            "body.stage1.0.norm1.weight",
            "body.stage1.0.norm1.bias",
            "body.stage1.0.attn.qkv.weight",
            "body.stage1.0.attn.qkv.bias",
            "body.stage1.0.mlp.3.weight",
            "body.stage1.0.mlp.3.bias",
            "body.stage2.0.norm1.weight",
            "body.stage2.0.mlp.3.weight",
            "body.stage2.0.mlp.3.bias",
            "body.stage2.1.norm1.weight",
            "body.stage2.1.norm1.bias",
            "body.stage2.1.attn.qkv.weight",
            "body.stage2.1.attn.qkv.bias",
            "body.stage2.1.attn.proj.weight",
            "anything",
        ]
        pattern = r"body\.stage(\d+)\.(\d+)"
        groups = training_utils.group_by_regex(layer_names, pattern)

        # First group should be the stem
        self.assertEqual(len(groups[0]), 4)
        self.assertEqual(groups[0][-1], "stem.proj.bias")

        # Second should only include the stage1 blocks
        self.assertEqual(len(groups[1]), 6)
        self.assertEqual(groups[1][0], "body.stage1.0.norm1.weight")
        self.assertEqual(groups[1][-1], "body.stage1.0.mlp.3.bias")

        # 3rd is stage2 seq 0
        self.assertEqual(len(groups[2]), 3)
        self.assertEqual(groups[2][0], "body.stage2.0.norm1.weight")
        self.assertEqual(groups[2][-1], "body.stage2.0.mlp.3.bias")

        # 4th is stage2 seq 1
        self.assertEqual(len(groups[3]), 5)
        self.assertEqual(groups[3][0], "body.stage2.1.norm1.weight")
        self.assertEqual(groups[3][-1], "body.stage2.1.attn.proj.weight")

        # Last group, catch all of the rest
        self.assertEqual(len(groups[-1]), 1)
        self.assertEqual(groups[-1][0], "anything")

    def test_freeze_layers_by_block_group_regex(self) -> None:
        model = ViT(
            3,
            2,
            config={
                "patch_size": 32,
                "num_layers": 12,
                "num_heads": 8,
                "hidden_dim": 128,
                "mlp_dim": 512,
                "num_reg_tokens": 0,
                "drop_path_rate": 0.0,
            },
        )
        frozen_layers = training_utils.freeze_layers_by_block_group_regex(model, 2)

        self.assertEqual(frozen_layers, 2)
        self.assertFalse(model.class_token.requires_grad)
        self.assertFalse(model.pos_embedding.requires_grad)
        self.assertFalse(model.conv_proj.weight.requires_grad)
        self.assertFalse(model.encoder.block[0].norm1.weight.requires_grad)
        self.assertFalse(model.encoder.block[1].norm1.weight.requires_grad)
        self.assertTrue(model.encoder.block[2].norm1.weight.requires_grad)
        self.assertTrue(model.classifier.weight.requires_grad)

        model = ViT(
            3,
            2,
            config={
                "patch_size": 32,
                "num_layers": 12,
                "num_heads": 8,
                "hidden_dim": 128,
                "mlp_dim": 512,
                "num_reg_tokens": 0,
                "drop_path_rate": 0.0,
            },
        )
        frozen_layers = training_utils.freeze_layers_by_block_group_regex(model, 0)

        self.assertEqual(frozen_layers, 0)
        self.assertFalse(model.class_token.requires_grad)
        self.assertFalse(model.pos_embedding.requires_grad)
        self.assertFalse(model.conv_proj.weight.requires_grad)
        self.assertTrue(model.encoder.block[0].norm1.weight.requires_grad)
        self.assertTrue(model.classifier.weight.requires_grad)

        model = torch.nn.Sequential(
            torch.nn.Linear(4, 4),
            torch.nn.ReLU(),
            torch.nn.Linear(4, 2),
        )

        with self.assertRaises(ValueError):
            training_utils.freeze_layers_by_block_group_regex(model, 1)

    def test_freeze_layers_by_block_group_regex_with_interleaved_transition(self) -> None:
        class ToyNet(torch.nn.Module):
            block_group_regex = r"body\.stage(\d+)\.blocks\.(\d+)"

            def __init__(self) -> None:
                super().__init__()
                self.stem = torch.nn.Linear(4, 4)
                self.body = torch.nn.Module()

                self.body.stage1 = torch.nn.Module()
                self.body.stage1.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])

                self.body.stage2 = torch.nn.Module()
                self.body.stage2.downsample = torch.nn.Linear(4, 4)
                self.body.stage2.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])

                self.head = torch.nn.Linear(4, 2)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                raise NotImplementedError

        model = ToyNet()
        frozen_layers = training_utils.freeze_layers_by_block_group_regex(model, 2)

        self.assertEqual(frozen_layers, 2)
        self.assertFalse(model.stem.weight.requires_grad)
        self.assertFalse(model.body.stage1.blocks[0].weight.requires_grad)
        self.assertFalse(model.body.stage2.downsample.weight.requires_grad)
        self.assertFalse(model.body.stage2.blocks[0].weight.requires_grad)
        self.assertTrue(model.head.weight.requires_grad)

    def test_freeze_modules_by_name_is_additive(self) -> None:
        model = ViT(
            3,
            2,
            config={
                "patch_size": 32,
                "num_layers": 6,
                "num_heads": 4,
                "hidden_dim": 64,
                "mlp_dim": 256,
                "num_reg_tokens": 0,
                "drop_path_rate": 0.0,
            },
        )
        training_utils.freeze_layers_by_block_group_regex(model, 4)
        selected_modules = [model.encoder.block[5].mlp, model.encoder.block[5].norm2]

        training_utils.freeze_modules_by_name(model, ["encoder.block.5.mlp", "encoder.block.5.norm2"])

        self.assertTrue(all(parameter.requires_grad is False for parameter in model.encoder.block[3].parameters()))
        self.assertTrue(all(parameter.requires_grad is True for parameter in model.encoder.block[4].parameters()))
        self.assertTrue(
            all(parameter.requires_grad is False for module in selected_modules for parameter in module.parameters())
        )
        self.assertTrue(all(parameter.requires_grad is True for parameter in model.encoder.block[5].attn.parameters()))
        self.assertTrue(model.classifier.weight.requires_grad)

        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
        with self.assertRaises(ValueError):
            training_utils.freeze_modules_by_name(model, ["0", "missing"])

        self.assertTrue(model[0].weight.requires_grad)

    def test_fsdp_modules_from_min_num_params(self) -> None:
        class ToyNet(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.stem = torch.nn.Linear(4, 4)
                self.block = torch.nn.Sequential(
                    torch.nn.Linear(4, 128),
                    torch.nn.ReLU(),
                    torch.nn.Linear(128, 4),
                )
                self.head = torch.nn.Linear(4, 2)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                raise NotImplementedError

        net = ToyNet()
        name_by_id = {id(m): n for n, m in net.named_modules()}

        modules = fsdp_utils.modules_from_min_num_params(net, min_num_params=500)
        module_names = [name_by_id[id(m)] for m in modules]
        self.assertEqual(set(module_names), {"block.0", "block.2"})
        self.assertNotIn("block", module_names)

        modules = fsdp_utils.modules_from_min_num_params(net, min_num_params=800)
        module_names = [name_by_id[id(m)] for m in modules]
        self.assertEqual(module_names, ["block"])

        modules = fsdp_utils.modules_from_min_num_params(net, min_num_params=10_000)
        self.assertEqual(modules, [])

    def test_fsdp_modules_from_stages(self) -> None:
        resnext = ResNeXt(3, 2, config={"units": [1, 1, 1, 1]})
        modules = fsdp_utils.modules_from_stages(resnext)
        self.assertEqual(
            modules, [resnext.stem, resnext.body.stage1, resnext.body.stage2, resnext.body.stage3, resnext.body.stage4]
        )

    def test_ra_sampler(self) -> None:
        dataset = list(range(512))
        sampler = training_utils.RASampler(dataset, num_replicas=2, rank=0, shuffle=False, repetitions=1)
        self.assertEqual(len(sampler), 256)  # Each rank gets half the dataset
        sampler = training_utils.RASampler(dataset, num_replicas=2, rank=1, shuffle=False, repetitions=2)
        self.assertEqual(len(sampler), 256)

        sampler = training_utils.RASampler(dataset, num_replicas=2, rank=0, shuffle=False, repetitions=1)
        sample_iterator = iter(sampler)
        self.assertEqual(next(sample_iterator), 0)
        self.assertEqual(next(sample_iterator), 2)

        sampler = training_utils.RASampler(dataset, num_replicas=2, rank=0, shuffle=False, repetitions=2)
        sample_iterator = iter(sampler)
        self.assertEqual(next(sample_iterator), 0)
        self.assertEqual(next(sample_iterator), 1)

        sampler = training_utils.RASampler(dataset, num_replicas=2, rank=0, shuffle=False, repetitions=4)
        sample_iterator = iter(sampler)
        self.assertEqual(next(sample_iterator), 0)
        self.assertEqual(next(sample_iterator), 0)
        self.assertEqual(next(sample_iterator), 1)

        # Sanity check for shuffle
        sampler = training_utils.RASampler(dataset, num_replicas=2, rank=0, shuffle=True, repetitions=4)
        sampler.set_epoch(1)
        sample_iterator = iter(sampler)
        self.assertLessEqual(next(sample_iterator), 512)

    def test_infinite_sampler(self) -> None:
        dataset = list(range(5))
        sampler = training_utils.InfiniteSampler(dataset, shuffle=False)
        samples = list(itertools.islice(iter(sampler), 8))
        self.assertEqual(samples, [0, 1, 2, 3, 4, 0, 1, 2])
        self.assertEqual(len(sampler), 5)

        # Shuffle
        sampler = training_utils.InfiniteSampler(dataset, shuffle=True)
        samples = list(itertools.islice(iter(sampler), 20))
        counts = {value: 0 for value in dataset}
        for sample in samples:
            counts[sample] += 1

        # Each value should have been sampled exactly 4 times
        for value in dataset:
            self.assertEqual(counts[value], 4)

    def test_infinite_distributed_sampler(self) -> None:
        dataset = list(range(5))
        sampler_rank0 = training_utils.InfiniteDistributedSampler(dataset, num_replicas=2, rank=0, shuffle=False)
        sampler_rank1 = training_utils.InfiniteDistributedSampler(dataset, num_replicas=2, rank=1, shuffle=False)
        samples_rank0 = list(itertools.islice(iter(sampler_rank0), 6))
        samples_rank1 = list(itertools.islice(iter(sampler_rank1), 6))
        self.assertEqual(samples_rank0, [0, 2, 4, 0, 2, 4])
        self.assertEqual(samples_rank1, [1, 3, 0, 1, 3, 0])
        self.assertEqual(len(sampler_rank0), 3)
        self.assertEqual(len(sampler_rank1), 3)

        # Shuffle
        dataset = list(range(8))
        sampler_rank0 = training_utils.InfiniteDistributedSampler(dataset, num_replicas=2, rank=0, shuffle=True)
        sampler_rank1 = training_utils.InfiniteDistributedSampler(dataset, num_replicas=2, rank=1, shuffle=True)
        samples_rank0 = list(itertools.islice(iter(sampler_rank0), 24))
        samples_rank1 = list(itertools.islice(iter(sampler_rank1), 24))
        epoch_size = len(sampler_rank0)
        num_epochs = len(samples_rank0) // epoch_size
        dataset_set = set(dataset)
        self.assertEqual(len(samples_rank0), len(samples_rank1))

        for epoch in range(num_epochs):
            start = epoch * epoch_size
            end = start + epoch_size
            chunk_rank0 = samples_rank0[start:end]
            chunk_rank1 = samples_rank1[start:end]
            self.assertTrue(set(chunk_rank0).isdisjoint(chunk_rank1))
            self.assertEqual(set(chunk_rank0).union(set(chunk_rank1)), dataset_set)

        counts = {value: 0 for value in dataset}
        for sample in samples_rank0 + samples_rank1:
            counts[sample] += 1

        for value in dataset:
            self.assertEqual(counts[value], num_epochs)

    def test_infinite_ra_sampler(self) -> None:
        dataset = list(range(512))
        sampler = training_utils.InfiniteRASampler(dataset, num_replicas=2, rank=0, shuffle=False, repetitions=4)
        samples = list(itertools.islice(iter(sampler), 1026))
        self.assertEqual(len(sampler), 1024)
        self.assertEqual(samples[0], 0)
        self.assertEqual(samples[1], 0)
        self.assertEqual(samples[255], 127)
        self.assertEqual(samples[256], 128)
        self.assertEqual(samples[257], 128)
        self.assertEqual(samples[1022], 511)
        self.assertEqual(samples[1023], 511)
        self.assertEqual(samples[1024], 0)
        self.assertEqual(samples[1025], 0)

    def test_infinite_sampler_with_dataloader(self) -> None:
        dataset = list(range(16))
        batch_size = 4
        batches_per_epoch = 10  # 2.5 passes per virtual epoch

        def consume(begin_epoch: int, num_epochs: int) -> list[int]:
            sampler = training_utils.InfiniteSampler(dataset, shuffle=True, seed=0)
            loader = torch.utils.data.DataLoader(
                dataset, batch_size=batch_size, sampler=sampler, num_workers=2, prefetch_factor=2
            )
            sampler.set_start_sample((begin_epoch - 1) * batches_per_epoch * batch_size)
            train_iter = iter(loader)
            stream = []
            for _ in range(num_epochs * batches_per_epoch):
                stream.extend(next(train_iter).tolist())

            return stream

        full = consume(begin_epoch=1, num_epochs=4)
        passes = [tuple(full[i : i + len(dataset)]) for i in range(0, len(full), len(dataset))]
        self.assertEqual(len(set(passes)), len(passes))
        for p in passes:
            self.assertEqual(sorted(p), dataset)

        resumed = consume(begin_epoch=3, num_epochs=2)
        self.assertEqual(resumed, full[2 * batches_per_epoch * batch_size :])

    def test_infinite_samplers_start_sample(self) -> None:
        # Starting at any sample (mid-pass, pass boundary, several passes in) must continue the same stream
        dataset = list(range(10))
        samplers: list[Callable[[], training_utils.InfiniteSamplerBase]] = [
            lambda: training_utils.InfiniteSampler(dataset, shuffle=True, seed=1),
            lambda: training_utils.InfiniteDistributedSampler(dataset, num_replicas=3, rank=2, shuffle=True, seed=1),
            lambda: training_utils.InfiniteRASampler(
                dataset, num_replicas=3, rank=1, shuffle=True, seed=1, repetitions=3
            ),
        ]
        for make_sampler in samplers:
            full = list(itertools.islice(iter(make_sampler()), 60))
            pass_len = len(make_sampler())
            for start in (1, pass_len - 1, pass_len, 2 * pass_len + 3):
                sampler = make_sampler()
                sampler.set_start_sample(start)
                resumed = list(itertools.islice(iter(sampler), 60 - start))
                self.assertEqual(resumed, full[start:], f"{type(sampler).__name__} start={start}")

    def test_optimizer_parameter_groups(self) -> None:
        def expand_parameter_groups(
            current_model: torch.nn.Module, groups: list[dict[str, Any]]
        ) -> list[dict[str, Any]]:
            group_by_parameter = {
                id(parameter): {**group, "params": parameter} for group in groups for parameter in group["params"]
            }
            return [group_by_parameter[id(parameter)] for parameter in current_model.parameters()]

        model = torch.nn.Sequential(
            torch.nn.Linear(1, 2),
            torch.nn.BatchNorm1d(2),
            torch.nn.Linear(2, 1, bias=False),
        )
        params = training_utils.optimizer_parameter_groups(model, 0.1, 0.1)
        self.assertEqual(len(params), 1)
        self.assertEqual([id(parameter) for parameter in params[0]["params"]], [id(p) for p in model.parameters()])

        params = expand_parameter_groups(model, params)  # Linear + bias + norm std + norm mean + linear
        self.assertEqual(params[0]["weight_decay"], 0.1)
        self.assertEqual(params[1]["weight_decay"], 0.1)
        self.assertEqual(params[2]["weight_decay"], 0.1)
        self.assertEqual(params[3]["weight_decay"], 0.1)
        self.assertEqual(params[4]["weight_decay"], 0.1)
        self.assertEqual(params[0]["lr_scale"], 1.0)
        self.assertIsInstance(params[0]["params"], torch.Tensor)

        # Test bias
        params = training_utils.optimizer_parameter_groups(model, 0.1, 0.1, custom_keys_weight_decay=[("bias", 0)])
        self.assertEqual(len(params), 2)
        model_params = list(model.parameters())
        self.assertEqual([id(p) for p in params[0]["params"]], [id(model_params[i]) for i in (0, 2, 4)])
        self.assertEqual([id(p) for p in params[1]["params"]], [id(model_params[i]) for i in (1, 3)])

        params = expand_parameter_groups(model, params)
        self.assertEqual(params[0]["weight_decay"], 0.1)
        self.assertEqual(params[1]["weight_decay"], 0.0)
        self.assertEqual(params[2]["weight_decay"], 0.1)
        self.assertEqual(params[3]["weight_decay"], 0.0)
        self.assertEqual(params[4]["weight_decay"], 0.1)

        # Test norm
        params = training_utils.optimizer_parameter_groups(model, 0.1, 0.1, norm_weight_decay=0)
        params = expand_parameter_groups(model, params)
        self.assertEqual(params[0]["weight_decay"], 0.1)
        self.assertEqual(params[1]["weight_decay"], 0.1)
        self.assertEqual(params[2]["weight_decay"], 0.0)
        self.assertEqual(params[3]["weight_decay"], 0.0)
        self.assertEqual(params[4]["weight_decay"], 0.1)

        # Test bias and norm
        params = training_utils.optimizer_parameter_groups(
            model, 0.1, 0.1, norm_weight_decay=0, custom_keys_weight_decay=[("bias", 0)]
        )
        params = expand_parameter_groups(model, params)
        self.assertEqual(params[0]["weight_decay"], 0.1)
        self.assertEqual(params[1]["weight_decay"], 0.0)
        self.assertEqual(params[2]["weight_decay"], 0.0)
        self.assertEqual(params[3]["weight_decay"], 0.0)
        self.assertEqual(params[4]["weight_decay"], 0.1)

        # Test layer decay
        params = training_utils.optimizer_parameter_groups(model, 0, 0.1, layer_decay=0.1)
        params = expand_parameter_groups(model, params)
        self.assertAlmostEqual(params[0]["lr_scale"], 1e-2)
        self.assertAlmostEqual(params[1]["lr_scale"], 1e-2)
        self.assertEqual(params[2]["lr_scale"], 0.1)
        self.assertEqual(params[3]["lr_scale"], 0.1)
        self.assertEqual(params[4]["lr_scale"], 1.0)

        model = ResNeXt(3, 2, config={"units": [3, 4, 6, 3]})
        params = training_utils.optimizer_parameter_groups(model, 0, 0.1, layer_decay=0.1)
        params = expand_parameter_groups(model, params)
        self.assertEqual(params[-1]["lr_scale"], 1.0)
        self.assertEqual(params[-2]["lr_scale"], 1.0)
        self.assertEqual(params[-3]["lr_scale"], 0.1)

        model = ViT(
            3,
            2,
            config={
                "patch_size": 32,
                "num_layers": 12,
                "num_heads": 8,
                "hidden_dim": 128,
                "mlp_dim": 512,
                "num_reg_tokens": 0,
                "drop_path_rate": 0.0,
            },
        )
        params = training_utils.optimizer_parameter_groups(model, 0, 0.1, layer_decay=0.1)
        params = expand_parameter_groups(model, params)
        for param in params[-4:]:  # Head + norm
            self.assertEqual(param["lr_scale"], 1.0)
        for param in params[-16:-4]:  # Block 12
            self.assertAlmostEqual(param["lr_scale"], 0.1)
        for param in params[-28:-16]:  # Block 12
            self.assertAlmostEqual(param["lr_scale"], 0.01)
        for param in params[:4]:  # CLS token, positional encoding and conv_proj
            self.assertAlmostEqual(param["lr_scale"], 1e-13)

        # Test layer decay with custom options
        model = ViT(
            3,
            2,
            config={
                "patch_size": 32,
                "num_layers": 12,
                "num_heads": 8,
                "hidden_dim": 128,
                "mlp_dim": 512,
                "num_reg_tokens": 0,
                "drop_path_rate": 0.0,
            },
        )
        params = training_utils.optimizer_parameter_groups(model, 0, 0.1, layer_decay=0.1, layer_decay_min_scale=0.01)
        params = expand_parameter_groups(model, params)
        for param in params[-4:]:  # Head + norm
            self.assertEqual(param["lr_scale"], 1.0)
        for param in params[-16:-4]:  # Block 12
            self.assertAlmostEqual(param["lr_scale"], 0.1)
        for param in params[-28:-16]:  # Block 12
            self.assertAlmostEqual(param["lr_scale"], 0.01)
        for param in params[-40:-28]:  # Block 11
            self.assertAlmostEqual(param["lr_scale"], 0.01)
        for param in params[:4]:  # CLS token, positional encoding and conv_proj
            self.assertAlmostEqual(param["lr_scale"], 0.01)

        model = ViT(
            3,
            2,
            config={
                "patch_size": 32,
                "num_layers": 12,
                "num_heads": 8,
                "hidden_dim": 128,
                "mlp_dim": 512,
                "num_reg_tokens": 0,
                "drop_path_rate": 0.0,
            },
        )
        params = training_utils.optimizer_parameter_groups(
            model, 0, 0.1, layer_decay=0.1, layer_decay_no_opt_scale=1e-4
        )
        params = expand_parameter_groups(model, params)
        for param in params[-4:]:  # Head + norm
            self.assertTrue(param["params"].requires_grad)
        for param in params[-16:-4]:  # Block 12
            self.assertTrue(param["params"].requires_grad)
        for param in params[:4]:  # CLS token, positional encoding and conv_proj
            self.assertFalse(param["params"].requires_grad)

        # Test backbone
        model = torch.nn.Sequential(
            OrderedDict(
                {
                    "backbone": torch.nn.Sequential(
                        OrderedDict(
                            {
                                "linear": torch.nn.Linear(1, 2),
                                "norm": torch.nn.BatchNorm1d(2),
                            }
                        )
                    ),
                    "classifier": torch.nn.Linear(2, 1, bias=False),
                }
            )
        )
        params = training_utils.optimizer_parameter_groups(model, 0, 0.1, backbone_lr=0.1)
        params = expand_parameter_groups(model, params)
        for param in params[:4]:  # Linear + norm
            self.assertEqual(param["lr"], 0.1)
        for param in params[4:]:
            self.assertNotIn("lr", param)

        # Test backbone with layer decay (backbone_lr should NOT be affected by lr_scale)
        params = training_utils.optimizer_parameter_groups(model, 0, 0.1, backbone_lr=0.01, layer_decay=0.1)
        params = expand_parameter_groups(model, params)
        self.assertAlmostEqual(params[0]["lr"], 0.01)
        self.assertAlmostEqual(params[1]["lr"], 0.01)
        self.assertAlmostEqual(params[2]["lr"], 0.01)
        self.assertAlmostEqual(params[3]["lr"], 0.01)
        self.assertNotIn("lr", params[4])  # classifier (lr_scale=1.0, no backbone_lr)

        # Test backbone layer decay
        params = training_utils.optimizer_parameter_groups(model, 0, 0.1, backbone_layer_decay=0.1)
        params = expand_parameter_groups(model, params)
        self.assertAlmostEqual(params[0]["lr_scale"], 0.1)
        self.assertAlmostEqual(params[1]["lr_scale"], 0.1)
        self.assertEqual(params[2]["lr_scale"], 1.0)
        self.assertEqual(params[3]["lr_scale"], 1.0)
        self.assertEqual(params[4]["lr_scale"], 1.0)

        self.assertAlmostEqual(params[0]["lr"], 0.01)
        self.assertAlmostEqual(params[1]["lr"], 0.01)
        self.assertNotIn("lr", params[2])
        self.assertNotIn("lr", params[3])
        self.assertNotIn("lr", params[4])

        params = training_utils.optimizer_parameter_groups(model, 0, 0.1, backbone_lr=0.01, backbone_layer_decay=0.1)
        params = expand_parameter_groups(model, params)
        self.assertAlmostEqual(params[0]["lr"], 0.001)
        self.assertAlmostEqual(params[1]["lr"], 0.001)
        self.assertAlmostEqual(params[2]["lr"], 0.01)
        self.assertAlmostEqual(params[3]["lr"], 0.01)
        self.assertNotIn("lr", params[4])

        model = torch.nn.ModuleDict(
            {
                "student": torch.nn.Sequential(
                    OrderedDict(
                        {
                            "backbone": torch.nn.Sequential(
                                OrderedDict(
                                    {
                                        "linear": torch.nn.Linear(1, 2),
                                        "norm": torch.nn.BatchNorm1d(2),
                                    }
                                )
                            ),
                            "head": torch.nn.Linear(2, 1, bias=False),
                        }
                    )
                ),
                "teacher": torch.nn.Sequential(
                    OrderedDict(
                        {
                            "backbone": torch.nn.Sequential(
                                OrderedDict(
                                    {
                                        "linear": torch.nn.Linear(1, 2),
                                        "norm": torch.nn.BatchNorm1d(2),
                                    }
                                )
                            ),
                            "head": torch.nn.Linear(2, 1, bias=False),
                        }
                    )
                ),
            }
        )
        params = training_utils.optimizer_parameter_groups(
            model, 0, 0.1, backbone_layer_decay=0.1, backbone_prefix="student.backbone"
        )
        params = expand_parameter_groups(model, params)
        self.assertAlmostEqual(params[0]["lr_scale"], 0.1)
        self.assertAlmostEqual(params[1]["lr_scale"], 0.1)
        self.assertEqual(params[2]["lr_scale"], 1.0)
        self.assertEqual(params[3]["lr_scale"], 1.0)
        self.assertEqual(params[4]["lr_scale"], 1.0)
        self.assertEqual(params[5]["lr_scale"], 1.0)
        self.assertEqual(params[6]["lr_scale"], 1.0)
        self.assertEqual(params[7]["lr_scale"], 1.0)
        self.assertEqual(params[8]["lr_scale"], 1.0)
        self.assertEqual(params[9]["lr_scale"], 1.0)
        self.assertAlmostEqual(params[0]["lr"], 0.01)
        self.assertAlmostEqual(params[1]["lr"], 0.01)
        self.assertNotIn("lr", params[4])
        self.assertNotIn("lr", params[5])

        # Test bias
        model = torch.nn.Sequential(
            torch.nn.Linear(1, 2),
            torch.nn.BatchNorm1d(2),
            torch.nn.Linear(2, 1, bias=False),
        )
        params = training_utils.optimizer_parameter_groups(model, 0, 0.1, bias_lr=0.01)
        params = expand_parameter_groups(model, params)
        self.assertEqual(params[1]["lr"], 0.01)
        self.assertEqual(params[3]["lr"], 0.01)

        # Test custom_layer_wd
        model = torch.nn.Sequential(
            torch.nn.Conv1d(3, 16, kernel_size=3),
            torch.nn.BatchNorm2d(16),
            torch.nn.Conv1d(16, 24, kernel_size=3),
        )
        custom_layer_wd = {"0.weight": 0.01, "1.": 0.05}
        params = training_utils.optimizer_parameter_groups(model, 0.1, 0.1, custom_layer_weight_decay=custom_layer_wd)
        params = expand_parameter_groups(model, params)

        # Check that custom weight decay is applied correctly
        for pg in params:
            wd = pg["weight_decay"]
            param_tensor = pg["params"]
            param_name = None
            for name, p in model.named_parameters():
                if p is param_tensor:
                    param_name = name
                    break

            if param_name == "0.weight":
                self.assertEqual(wd, 0.01)
            elif param_name is not None and param_name.startswith("1."):
                self.assertEqual(wd, 0.05)
            elif param_name is not None and param_name.startswith("2."):
                self.assertEqual(wd, 0.1)

        # Test custom_layer_wd with norm_weight_decay (custom_layer_wd should take precedence)
        params = training_utils.optimizer_parameter_groups(
            model, 0.1, 0.1, norm_weight_decay=0.0, custom_layer_weight_decay={"2.weight": 0.02}
        )
        params = expand_parameter_groups(model, params)
        for pg in params:
            param_tensor = pg["params"]
            param_name = None
            for name, p in model.named_parameters():
                if p is param_tensor:
                    param_name = name
                    break

            if param_name == "2.weight":
                self.assertEqual(pg["weight_decay"], 0.02)
            elif param_name is not None and param_name.startswith("1."):
                self.assertEqual(pg["weight_decay"], 0.0)
            elif param_name is not None and param_name in ("0.weight", "0.bias"):
                self.assertEqual(pg["weight_decay"], 0.1)

    def test_lr_scale_with_optimizer_and_scheduler(self) -> None:
        model = torch.nn.Sequential(
            torch.nn.Linear(10, 20),
            torch.nn.BatchNorm1d(20),
            torch.nn.Linear(20, 10, bias=False),
        )

        base_lr = 1.0
        params = training_utils.optimizer_parameter_groups(model, 0.01, base_lr, layer_decay=0.1)

        # Create optimizer
        args = argparse.Namespace(opt="sgd", lr=base_lr, momentum=0.9, wd=0.01, nesterov=False)
        optimizer = training_utils.get_optimizer(params, base_lr, args)

        # Verify initial learning rates are set correctly (base_lr * lr_scale for groups with lr_scale != 1.0)
        self.assertEqual(len(optimizer.param_groups), 3)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], base_lr * 0.01)
        self.assertAlmostEqual(optimizer.param_groups[1]["lr"], base_lr * 0.1)
        self.assertAlmostEqual(optimizer.param_groups[2]["lr"], base_lr)

        initial_lrs = [pg["lr"] for pg in optimizer.param_groups]
        optimizer.zero_grad()

        # Create dummy gradients
        for param in model.parameters():
            if param.requires_grad:
                param.grad = torch.randn_like(param) * 0.01

        optimizer.step()

        # Verify learning rates are unchanged after optimizer step
        for i, pg in enumerate(optimizer.param_groups):
            self.assertAlmostEqual(pg["lr"], initial_lrs[i])

        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)

        # Perform optimizer step before scheduler step (correct PyTorch order)
        optimizer.zero_grad()
        for param in model.parameters():
            if param.requires_grad:
                param.grad = torch.randn_like(param) * 0.01

        optimizer.step()
        scheduler.step()

        # Verify all learning rates are scaled by gamma=0.5, maintaining relative differences
        expected_lrs_after_step1 = [lr * 0.5 for lr in initial_lrs]
        for i, pg in enumerate(optimizer.param_groups):
            self.assertAlmostEqual(pg["lr"], expected_lrs_after_step1[i], places=6)

        # Verify relative ratios are maintained
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"] / optimizer.param_groups[1]["lr"], 0.1, places=6)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"] / optimizer.param_groups[2]["lr"], 0.01, places=6)
        self.assertAlmostEqual(optimizer.param_groups[1]["lr"] / optimizer.param_groups[2]["lr"], 0.1, places=6)

        # Another training iteration
        optimizer.zero_grad()
        for param in model.parameters():
            if param.requires_grad:
                param.grad = torch.randn_like(param) * 0.01

        optimizer.step()
        scheduler.step()
        expected_lrs_after_step2 = [lr * 0.5 for lr in expected_lrs_after_step1]
        for i, pg in enumerate(optimizer.param_groups):
            self.assertAlmostEqual(pg["lr"], expected_lrs_after_step2[i], places=6)

        # Verify relative ratios are still maintained
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"] / optimizer.param_groups[1]["lr"], 0.1, places=6)

        # Test custom layer LR scale with CosineLR scheduler
        model = torch.nn.Sequential(
            torch.nn.Conv1d(3, 16, kernel_size=3),
            torch.nn.BatchNorm2d(16),
            torch.nn.Conv1d(16, 24, kernel_size=3),
        )

        base_lr = 0.1
        custom_layer_lr_scale = {"0.weight": 0.01, "1.": 0.1}  # First conv scaled down, BN scaled down

        params = training_utils.optimizer_parameter_groups(
            model, 0.01, base_lr, custom_layer_lr_scale=custom_layer_lr_scale
        )
        optimizer = training_utils.get_optimizer(params, base_lr, args)

        # Verify custom LR scaling is applied
        for i, pg in enumerate(optimizer.param_groups):
            lr_scale = pg.get("lr_scale", 1.0)
            if lr_scale == 0.01:  # 0.weight group
                self.assertAlmostEqual(pg["lr"], base_lr * 0.01)
            elif lr_scale == 0.1:  # 1.* groups (BatchNorm)
                self.assertAlmostEqual(pg["lr"], base_lr * 0.1)
            elif lr_scale == 1.0:  # Other groups (2.* conv)
                self.assertAlmostEqual(pg["lr"], base_lr)

        # Create CosineAnnealingLR scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=0)
        initial_lrs = [pg["lr"] for pg in optimizer.param_groups]

        # Step through multiple training iterations and verify relative ratios are maintained
        for _ in range(5):
            # Perform optimizer step before scheduler step (correct PyTorch order)
            optimizer.zero_grad()
            for param in model.parameters():
                if param.requires_grad:
                    param.grad = torch.randn_like(param) * 0.01

            optimizer.step()
            scheduler.step()

            # Verify relative ratios between groups are maintained
            for i in range(len(optimizer.param_groups)):
                for j in range(i + 1, len(optimizer.param_groups)):
                    if initial_lrs[j] > 0:  # Avoid division by zero
                        expected_ratio = initial_lrs[i] / initial_lrs[j]
                        actual_ratio = optimizer.param_groups[i]["lr"] / optimizer.param_groups[j]["lr"]
                        self.assertAlmostEqual(actual_ratio, expected_ratio, places=5)

    def test_get_optimizer(self) -> None:
        parser = argparse.ArgumentParser()
        training_cli.add_optimization_args(parser)
        training_cli.add_lr_wd_args(parser)
        for opt_type in typing.get_args(training_utils.OptimizerType):
            args = parser.parse_args(["--opt", opt_type])
            opt = training_utils.get_optimizer([{"params": []}], args.lr, args)
            self.assertIsInstance(opt, torch.optim.Optimizer)

        with self.assertRaises(ValueError):
            args = argparse.Namespace(opt="unknown")
            training_utils.get_optimizer([{"params": []}], 0.001, args)

        # Check custom params
        args = argparse.Namespace(opt="adamw", lr=0.1, wd=0.1, opt_eps=1e-6, opt_betas=[0.1, 0.2])
        opt = training_utils.get_optimizer([{"params": []}], args.lr, args)
        self.assertEqual(opt.defaults["eps"], 1e-6)
        self.assertSequenceEqual(opt.defaults["betas"], (0.1, 0.2))

    def test_get_scheduler(self) -> None:
        args = argparse.Namespace(opt="sgd", lr=0.1, momentum=0.9, wd=0, nesterov=False)
        opt = training_utils.get_optimizer([{"params": []}], args.lr, args)

        parser = argparse.ArgumentParser()
        training_cli.add_training_schedule_args(parser)
        training_cli.add_lr_scheduler_args(parser)
        training_cli.add_checkpoint_args(parser)
        for scheduler_type in typing.get_args(training_utils.SchedulerType):
            parse_args = ["--lr-scheduler", scheduler_type]
            if scheduler_type == "multistep":
                parse_args.extend(["--lr-steps", "10", "20"])

            args = parser.parse_args(parse_args)
            scheduler = training_utils.get_scheduler(opt, 1, args)
            self.assertIsInstance(scheduler, torch.optim.lr_scheduler.LRScheduler)

        # Unknown scheduler
        args = argparse.Namespace(
            lr_scheduler="unknown",
            warmup_epochs=5,
            cooldown_epochs=0,
            resume_epoch=0,
            epochs=10,
            lr_cosine_min=0.0,
            lr_step_size=1,
            lr_steps=[],
            lr_step_gamma=0.0,
            lr_power=1.0,
        )
        with self.assertRaises(ValueError):
            training_utils.get_scheduler(opt, 1, args)

        # Resume during warmup with all phases
        # steps_per_epoch = 10 (step update)
        # epochs = 20 => total_steps = 200
        # warmup_epochs = 5 => warmup_steps = 50
        # cooldown_epochs = 5 => cooldown_steps = 50
        # resume_epoch = 3 => begin_step = 3 * 10 = 30
        # remaining_warmup = warmup_steps - begin_step = 20
        # remaining_cooldown = 50
        # main_steps = 200 - 30 - 20 - 50 - 1 = 99
        # milestones:
        #   [remaining_warmup, remaining_warmup + main_steps + 1]
        #   [20, 20 + 99 + 1] = [20, 120]
        args_resume_warmup = argparse.Namespace(
            lr_scheduler="cosine",
            warmup_epochs=5,
            cooldown_epochs=5,
            resume_epoch=3,
            epochs=20,
            lr_cosine_min=1e-6,
            lr_cosine_fraction=1.0,
            lr_step_size=1,
            lr_steps=[],
            lr_step_gamma=0.0,
            lr_power=1.0,
            lr_warmup_decay=0.1,
        )
        scheduler = training_utils.get_scheduler(opt, steps_per_epoch=10, args=args_resume_warmup)

        self.assertIsInstance(scheduler, torch.optim.lr_scheduler.SequentialLR)
        self.assertEqual(len(scheduler._schedulers), 3)  # Expect Warmup, Main, Cooldown

        # Verify types of sub-schedulers
        self.assertIsInstance(scheduler._schedulers[0], torch.optim.lr_scheduler.LinearLR)
        self.assertIsInstance(scheduler._schedulers[1], torch.optim.lr_scheduler.CosineAnnealingLR)
        self.assertIsInstance(scheduler._schedulers[2], CooldownLR)

        # Verify lengths/parameters of sub-schedulers
        self.assertEqual(scheduler._schedulers[0].total_iters, 20)
        self.assertEqual(scheduler._schedulers[1].T_max, 99)
        self.assertEqual(scheduler._schedulers[2].total_steps, 50)

        # Verify milestones
        self.assertEqual(scheduler._milestones, [20, 120])

        # Resume after warmup with all phases
        # steps_per_epoch = 1 (epoch update)
        # epochs = 20
        # warmup_epochs = 5
        # cooldown_epochs = 5
        # resume_epoch = 7
        # remaining_warmup = 0
        # remaining_cooldown = 5
        # main_steps = 20 - 7 - 0 - 5 - 1 = 7
        # milestones:
        #   [remaining_warmup, remaining_warmup + main_steps + 1]
        #   [0, 0 + 7 + 1] = [0, 8]
        args_resume_warmup = argparse.Namespace(
            lr_scheduler="cosine",
            warmup_epochs=5,
            cooldown_epochs=5,
            resume_epoch=7,
            epochs=20,
            lr_cosine_min=1e-6,
            lr_cosine_fraction=1.0,
            lr_step_size=1,
            lr_steps=[],
            lr_step_gamma=0.0,
            lr_power=1.0,
            lr_warmup_decay=0.1,
        )
        scheduler = training_utils.get_scheduler(opt, steps_per_epoch=1, args=args_resume_warmup)

        self.assertIsInstance(scheduler, torch.optim.lr_scheduler.SequentialLR)
        self.assertEqual(len(scheduler._schedulers), 3)  # Expect Warmup, Main, Cooldown

        # Verify types of sub-schedulers
        self.assertIsInstance(scheduler._schedulers[0], torch.optim.lr_scheduler.LinearLR)
        self.assertIsInstance(scheduler._schedulers[1], torch.optim.lr_scheduler.CosineAnnealingLR)
        self.assertIsInstance(scheduler._schedulers[2], CooldownLR)

        # Verify lengths/parameters of sub-schedulers
        self.assertEqual(scheduler._schedulers[0].total_iters, 0)
        self.assertEqual(scheduler._schedulers[1].T_max, 7)
        self.assertEqual(scheduler._schedulers[2].total_steps, 5)

        # Verify milestones
        self.assertEqual(scheduler._milestones, [0, 8])

        # Resume during cooldown with all phases
        # steps_per_epoch = 10 (step update)
        # epochs = 20 => total_steps = 200
        # warmup_epochs = 5 => warmup_steps = 50
        # cooldown_epochs = 5 => cooldown_steps = 50
        # resume_epoch = 18 => begin_step = 18 * 10 = 180
        # remaining_warmup = warmup_steps - begin_step = 0
        # remaining_cooldown = 20
        # main_steps = -1
        # milestones:
        #   [remaining_warmup, remaining_warmup + main_steps + 1]
        #   [0, 0 + -1 + 1] = [0, 0]
        args_resume_warmup = argparse.Namespace(
            lr_scheduler="cosine",
            warmup_epochs=5,
            cooldown_epochs=5,
            resume_epoch=18,
            epochs=20,
            lr_cosine_min=1e-6,
            lr_cosine_fraction=1.0,
            lr_step_size=1,
            lr_steps=[],
            lr_step_gamma=0.0,
            lr_power=1.0,
            lr_warmup_decay=0.1,
        )
        scheduler = training_utils.get_scheduler(opt, steps_per_epoch=10, args=args_resume_warmup)

        self.assertIsInstance(scheduler, torch.optim.lr_scheduler.SequentialLR)
        self.assertEqual(len(scheduler._schedulers), 3)  # Expect Warmup, Main, Cooldown

        # Verify types of sub-schedulers
        self.assertIsInstance(scheduler._schedulers[0], torch.optim.lr_scheduler.LinearLR)
        self.assertIsInstance(scheduler._schedulers[1], torch.optim.lr_scheduler.CosineAnnealingLR)
        self.assertIsInstance(scheduler._schedulers[2], CooldownLR)

        # Verify lengths/parameters of sub-schedulers
        self.assertEqual(scheduler._schedulers[0].total_iters, 0)
        self.assertEqual(scheduler._schedulers[1].T_max, -1)
        self.assertEqual(scheduler._schedulers[2].total_steps, 20)

        # Verify milestones
        self.assertEqual(scheduler._milestones, [0, 0])

        # Test cosine_fraction inflates T_max
        args_cosine = argparse.Namespace(
            lr_scheduler="cosine",
            warmup_epochs=None,
            warmup_steps=None,
            cooldown_epochs=None,
            cooldown_steps=None,
            resume_epoch=None,
            epochs=100,
            lr_cosine_min=0.0,
            lr_cosine_fraction=1.0,
            lr_step_size=1,
            lr_steps=[],
            lr_step_gamma=0.0,
            lr_power=1.0,
        )
        scheduler_default = training_utils.get_scheduler(opt, steps_per_epoch=1, args=args_cosine)
        args_cosine.lr_cosine_fraction = 0.8
        scheduler_frac = training_utils.get_scheduler(opt, steps_per_epoch=1, args=args_cosine)

        # Default: T_max == main_steps (99)
        self.assertEqual(scheduler_default.T_max, 99)

        # With fraction 0.8: T_max == round(99 / 0.8) = 124
        self.assertEqual(scheduler_frac.T_max, 124)

    def test_lr_scaling(self) -> None:
        args = argparse.Namespace(
            lr=0.1, batch_size=128, grad_accum_steps=1, world_size=1, lr_scale=64, lr_scale_type="linear"
        )
        lr = training_utils.scale_lr(args)
        self.assertEqual(lr, 0.2)

        args = argparse.Namespace(
            lr=0.1, batch_size=128, grad_accum_steps=2, world_size=2, lr_scale=64, lr_scale_type="linear"
        )
        lr = training_utils.scale_lr(args)
        self.assertEqual(lr, 0.8)

        args = argparse.Namespace(
            lr=0.1, batch_size=128, grad_accum_steps=2, world_size=2, lr_scale=32, lr_scale_type="sqrt"
        )
        lr = training_utils.scale_lr(args)
        self.assertEqual(lr, 0.4)

    def test_smoothed_value(self) -> None:
        smoothed_value = training_utils.SmoothedValue(window_size=4)
        smoothed_value.update(1)
        self.assertEqual(smoothed_value.value, 1)
        self.assertEqual(smoothed_value.count, 1)
        self.assertEqual(smoothed_value.total, 1)

        smoothed_value.update(2)
        self.assertEqual(smoothed_value.value, 2)
        self.assertEqual(smoothed_value.count, 2)
        self.assertEqual(smoothed_value.total, 3)

        smoothed_value.update(3)
        smoothed_value.update(4)
        self.assertEqual(smoothed_value.value, 4)
        self.assertEqual(smoothed_value.count, 4)
        self.assertEqual(smoothed_value.total, 10)
        self.assertEqual(smoothed_value.avg, 2.5)

        smoothed_value.update(5)
        self.assertEqual(smoothed_value.value, 5)
        self.assertEqual(smoothed_value.count, 5)
        self.assertEqual(smoothed_value.total, 15)
        self.assertEqual(smoothed_value.avg, 3.5)
        self.assertEqual(smoothed_value.global_avg, 3)

        smoothed_value.synchronize_between_processes(torch.device("cpu"))

    def test_accuracy(self) -> None:
        y_true = torch.tensor([0, 1, 2, 0])
        y_pred = torch.tensor([[0.9, 0.1, 0.0], [0.8, 0.1, 0.1], [0.0, 0.1, 0.9], [0.1, 0.4, 0.5]])
        self.assertAlmostEqual(training_utils.accuracy(y_true, y_pred).item(), 2 / 4, places=6)

        y_true = torch.tensor([0, 1, 2, 0])
        y_pred = torch.tensor([0, 2, 2, 1])
        self.assertAlmostEqual(training_utils.accuracy(y_true, y_pred).item(), 2 / 4, places=6)

    def test_topk_accuracy(self) -> None:
        # pylint: disable=unbalanced-tuple-unpacking

        y_true = torch.tensor([0, 1, 2, 0])
        y_pred = torch.tensor(
            [
                [0.9, 0.1, 0.0],  # Top-1
                [0.8, 0.2, 0.1],  # Top-2
                [0.0, 0.1, 0.9],  # Top-1
                [0.1, 0.4, 0.5],  # None
            ]
        )
        acc1, acc2 = training_utils.topk_accuracy(y_true, y_pred, topk=(1, 2))
        self.assertAlmostEqual(acc1.item(), 2 / 4, places=6)
        self.assertAlmostEqual(acc2.item(), 3 / 4, places=6)

        y_true = torch.tensor([0, 1, 2, 0])
        y_pred = torch.tensor(
            [
                [0.9, 0.1, 0.0],
                [0.8, 0.2, 0.1],
                [0.0, 0.1, 0.9],
                [0.1, 0.4, 0.5],
            ]
        )
        (acc10,) = training_utils.topk_accuracy(y_true, y_pred, topk=(10,))
        self.assertAlmostEqual(acc10.item(), 1.0, places=6)

    def test_get_available_cpu_count(self) -> None:
        # Sanity check
        cpu_count = training_utils.get_available_cpu_count()
        self.assertIsInstance(cpu_count, int)
        self.assertGreaterEqual(cpu_count, 1)

    def test_parse_slurm_tasks_per_node(self) -> None:
        self.assertEqual(training_utils._parse_slurm_tasks_per_node("8"), 8)
        self.assertEqual(training_utils._parse_slurm_tasks_per_node("2(x3),1"), 2)

        # Heterogeneous nodes, use the largest task count
        self.assertEqual(training_utils._parse_slurm_tasks_per_node("1,4(x2)"), 4)

    def test_get_cpu_budget_single_process(self) -> None:
        self.assertEqual(training_utils.get_cpu_budget(32, distributed=False, env={}), 32)

        # Restricted CPU affinity
        self.assertEqual(training_utils.get_cpu_budget(4, distributed=False, env={}), 4)
        self.assertEqual(training_utils.get_cpu_budget(1, distributed=False, env={}), 1)

        # Rank variables with a world size of 1
        env = {"RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0"}
        self.assertEqual(training_utils.get_cpu_budget(32, distributed=False, env=env), 32)

    def test_get_cpu_budget_torchrun(self) -> None:
        # Local processes share the available CPUs
        env = {"RANK": "0", "WORLD_SIZE": "8", "LOCAL_WORLD_SIZE": "8"}
        self.assertEqual(training_utils.get_cpu_budget(64, distributed=True, env=env), 8)
        self.assertEqual(training_utils.get_cpu_budget(4, distributed=True, env=env), 1)

        # Multi-node, only local processes count
        env = {"RANK": "0", "WORLD_SIZE": "32", "LOCAL_WORLD_SIZE": "8"}
        self.assertEqual(training_utils.get_cpu_budget(64, distributed=True, env=env), 8)

        # Inside a Slurm task, limited by the step allocation
        env = {
            "RANK": "0",
            "WORLD_SIZE": "16",
            "LOCAL_WORLD_SIZE": "8",
            "SLURM_PROCID": "0",
            "SLURM_CPUS_PER_TASK": "64",
            "SLURM_CPUS_ON_NODE": "64",
        }
        self.assertEqual(training_utils.get_cpu_budget(128, distributed=True, env=env), 8)

        # Slurm allocation without enforced CPU affinity
        env = {
            "RANK": "0",
            "WORLD_SIZE": "8",
            "LOCAL_WORLD_SIZE": "8",
            "SLURM_PROCID": "0",
            "SLURM_CPUS_ON_NODE": "16",
        }
        self.assertEqual(training_utils.get_cpu_budget(64, distributed=True, env=env), 2)

        # Directly in an sbatch script, Slurm tasks are not torchrun ranks (SLURM_CPUS_PER_TASK ignored)
        env = {
            "RANK": "0",
            "WORLD_SIZE": "8",
            "LOCAL_WORLD_SIZE": "8",
            "SLURM_PROCID": "0",
            "SLURM_CPUS_PER_TASK": "8",
            "SLURM_CPUS_ON_NODE": "64",
            "SLURM_TASKS_PER_NODE": "8",
        }
        self.assertEqual(training_utils.get_cpu_budget(64, distributed=True, env=env), 8)

    def test_get_cpu_budget_slurm(self) -> None:
        # Explicit per-task allocation
        env = {"SLURM_PROCID": "0", "SLURM_CPUS_PER_TASK": "8", "SLURM_TASKS_PER_NODE": "8"}
        self.assertEqual(training_utils.get_cpu_budget(8, distributed=True, env=env), 8)
        self.assertEqual(training_utils.get_cpu_budget(64, distributed=True, env=env), 8)
        self.assertEqual(training_utils.get_cpu_budget(4, distributed=True, env=env), 4)

        # Tasks share the available CPUs
        env = {"SLURM_PROCID": "0", "SLURM_TASKS_PER_NODE": "4(x2)"}
        self.assertEqual(training_utils.get_cpu_budget(32, distributed=True, env=env), 8)

        # Step task count takes precedence over the job task count
        env = {"SLURM_PROCID": "0", "SLURM_TASKS_PER_NODE": "8(x2)", "SLURM_STEP_TASKS_PER_NODE": "4(x2)"}
        self.assertEqual(training_utils.get_cpu_budget(32, distributed=True, env=env), 8)

        # Step allocation without enforced CPU affinity
        env = {"SLURM_PROCID": "0", "SLURM_CPUS_ON_NODE": "16", "SLURM_TASKS_PER_NODE": "4"}
        self.assertEqual(training_utils.get_cpu_budget(64, distributed=True, env=env), 4)

        # Rank variables exported by an srun wrapper script
        env = {
            "RANK": "0",
            "WORLD_SIZE": "8",
            "LOCAL_RANK": "0",
            "SLURM_PROCID": "0",
            "SLURM_CPUS_PER_TASK": "4",
            "SLURM_CPUS_ON_NODE": "16",
        }
        self.assertEqual(training_utils.get_cpu_budget(64, distributed=True, env=env), 4)

    def test_get_cpu_budget_open_mpi(self) -> None:
        env = {"OMPI_COMM_WORLD_RANK": "0", "OMPI_COMM_WORLD_LOCAL_SIZE": "8"}
        self.assertEqual(training_utils.get_cpu_budget(64, distributed=True, env=env), 8)

        # Rank variables exported by an mpirun wrapper script
        env = {
            "RANK": "0",
            "WORLD_SIZE": "8",
            "LOCAL_RANK": "0",
            "OMPI_COMM_WORLD_RANK": "0",
            "OMPI_COMM_WORLD_LOCAL_SIZE": "8",
        }
        self.assertEqual(training_utils.get_cpu_budget(64, distributed=True, env=env), 8)

    def test_get_cpu_budget_missing_metadata(self) -> None:
        # Unknown local process count, assume one process per node (oversubscribes shared nodes)

        # Distributed launch by CLI
        self.assertEqual(training_utils.get_cpu_budget(64, distributed=True, env={}), 64)

        # Exported rank variables only
        env = {"RANK": "0", "WORLD_SIZE": "8", "LOCAL_RANK": "0"}
        self.assertEqual(training_utils.get_cpu_budget(64, distributed=True, env=env), 64)

        # Slurm without tasks per node
        env = {"SLURM_PROCID": "0", "SLURM_NTASKS": "8", "SLURM_LOCALID": "0"}
        self.assertEqual(training_utils.get_cpu_budget(64, distributed=True, env=env), 64)

        # Open MPI without local size
        env = {"OMPI_COMM_WORLD_RANK": "0", "OMPI_COMM_WORLD_SIZE": "8", "OMPI_COMM_WORLD_LOCAL_RANK": "0"}
        self.assertEqual(training_utils.get_cpu_budget(64, distributed=True, env=env), 64)

    def test_get_cpu_budget_limitations(self) -> None:
        # Known limitations, set --num-workers explicitly

        # Individually pinned processes are assumed to share the available CPUs (8 per process would be correct)
        env = {"RANK": "0", "WORLD_SIZE": "8", "LOCAL_WORLD_SIZE": "8"}
        self.assertEqual(training_utils.get_cpu_budget(8, distributed=True, env=env), 1)

        env = {"OMPI_COMM_WORLD_RANK": "0", "OMPI_COMM_WORLD_LOCAL_SIZE": "8"}
        self.assertEqual(training_utils.get_cpu_budget(8, distributed=True, env=env), 1)

        # Multiple torchrun launchers per Slurm node without enforced CPU affinity,
        # each divides the step allocation by its own ranks only (4 per process would be correct)
        env = {
            "RANK": "0",
            "WORLD_SIZE": "4",
            "LOCAL_WORLD_SIZE": "2",
            "SLURM_PROCID": "0",
            "SLURM_CPUS_PER_TASK": "8",
            "SLURM_CPUS_ON_NODE": "16",
        }
        self.assertEqual(training_utils.get_cpu_budget(64, distributed=True, env=env), 8)

        # Heterogeneous Slurm task counts, the largest applies to every node
        # (32 on the node with 2 tasks would be correct)
        env = {"SLURM_PROCID": "0", "SLURM_TASKS_PER_NODE": "8,2"}
        self.assertEqual(training_utils.get_cpu_budget(64, distributed=True, env=env), 8)

    def test_get_grad_norm(self) -> None:
        model = torch.nn.Sequential(
            torch.nn.Linear(1, 2),
            torch.nn.BatchNorm1d(2),
            torch.nn.Linear(2, 1, bias=False),
        )
        out: torch.Tensor = model(torch.rand((2, 1)))
        grad_norm = training_utils.get_grad_norm(model.parameters())
        self.assertEqual(grad_norm, 0.0)

        loss = out**2
        loss = loss.sum()
        loss.backward()
        grad_norm = training_utils.get_grad_norm(model.parameters())
        self.assertGreater(grad_norm, 0.0)

    def test_lerp_bf16_stochastic_rounding(self) -> None:
        ulp = 2**-7  # bfloat16 spacing in [1, 2)

        # Weight 0 leaves the tensors unchanged, weight 1 copies bfloat16 targets exactly
        tensor = torch.randn(64, 32).to(torch.bfloat16)
        target = torch.randn(64, 32).to(torch.bfloat16)
        original = tensor.clone()
        training_utils.lerp_bf16_stochastic_rounding_([tensor], [target], 0.0)
        torch.testing.assert_close(tensor, original, rtol=0, atol=0)
        training_utils.lerp_bf16_stochastic_rounding_([tensor], [target], 1.0)
        torch.testing.assert_close(tensor, target, rtol=0, atol=0)

        # Each value rounds to one of its two bfloat16 neighbors, never further away
        tensor = torch.ones(4096, dtype=torch.bfloat16)
        target = torch.full((4096,), 1.0 + ulp, dtype=torch.bfloat16)
        training_utils.lerp_bf16_stochastic_rounding_([tensor], [target], 0.3)
        self.assertTrue(torch.logical_or(tensor == 1.0, tensor == 1.0 + ulp).all())

        # Multiple tensors across chunks (including one larger than a chunk), with float32 targets
        shapes = [(3, 5), (100,), (2, 3, 4), (7,), (1,)]
        tensors = [torch.zeros(shape, dtype=torch.bfloat16) for shape in shapes]
        targets = [torch.full(shape, 2.0 * (i + 1)) for i, shape in enumerate(shapes)]
        training_utils.lerp_bf16_stochastic_rounding_(tensors, targets, 0.5, chunk_numel=16)
        for i, (tensor, shape) in enumerate(zip(tensors, shapes)):
            self.assertEqual(tensor.size(), torch.Size(shape))
            self.assertEqual(tensor.dtype, torch.bfloat16)
            torch.testing.assert_close(tensor, torch.full(shape, float(i + 1), dtype=torch.bfloat16), rtol=0, atol=0)

        # Empty input is a no-op
        training_utils.lerp_bf16_stochastic_rounding_([], [], 0.5)

    def test_ema_update(self) -> None:
        # Floating point tensors follow the decay formula, non floating point tensors are copied
        averaged = [torch.ones(3, 4), torch.tensor(1, dtype=torch.long)]
        current = [torch.full((3, 4), 3.0), torch.tensor(7, dtype=torch.long)]
        training_utils.ema_update_(averaged, current, 0.75)
        torch.testing.assert_close(averaged[0], torch.full((3, 4), 0.75 * 1.0 + 0.25 * 3.0))
        self.assertEqual(averaged[1].item(), 7)

        # bfloat16 tensors use a plain lerp unless stochastic rounding is set
        averaged = [torch.randn(64).to(torch.bfloat16), torch.randn(8)]
        current = [torch.randn(64).to(torch.bfloat16), torch.randn(8)]
        expected = [a.lerp(c, 0.1) for a, c in zip(averaged, current)]
        training_utils.ema_update_(averaged, current, 0.9)
        torch.testing.assert_close(averaged, expected, rtol=0, atol=0)

        expected_bf16 = averaged[0].clone()
        expected_fp32 = averaged[1].lerp(current[1], 0.1)
        training_utils.lerp_bf16_stochastic_rounding_(
            [expected_bf16], [current[0]], 0.1, generator=torch.Generator().manual_seed(0)
        )
        training_utils.ema_update_(
            averaged, current, 0.9, stochastic_rounding=True, generator=torch.Generator().manual_seed(0)
        )
        torch.testing.assert_close(averaged[0], expected_bf16, rtol=0, atol=0)
        torch.testing.assert_close(averaged[1], expected_fp32, rtol=0, atol=0)

        # Zero decay copies the current tensors
        training_utils.ema_update_(averaged, current, 0.0, stochastic_rounding=True)
        torch.testing.assert_close(averaged, current, rtol=0, atol=0)

    def test_linear_scheduler(self) -> None:
        schedule = training_utils.linear_scheduler(base_value=0.0, final_value=1.0, total_steps=8, anneal_end_step=3)
        self.assertEqual(len(schedule), 8)
        self.assertAlmostEqual(schedule[0], 0.0)
        self.assertAlmostEqual(schedule[1], 1 / 3)
        self.assertAlmostEqual(schedule[2], 2 / 3)
        self.assertAlmostEqual(schedule[3], 1.0)
        self.assertTrue(all(value == 1.0 for value in schedule[3:]))

        # Without truncation, anneal across the entire schedule
        schedule = training_utils.linear_scheduler(base_value=1.0, final_value=0.0, total_steps=5)
        self.assertEqual(schedule, [1.0, 0.75, 0.5, 0.25, 0.0])

        # An end step beyond the schedule does not reach the final value yet
        schedule = training_utils.linear_scheduler(base_value=0.0, final_value=1.0, total_steps=5, anneal_end_step=10)
        for value, expected in zip(schedule, [0.0, 0.1, 0.2, 0.3, 0.4], strict=True):
            self.assertAlmostEqual(value, expected)

    def test_cosine_scheduler(self) -> None:
        # Sanity check
        schedule = training_utils.cosine_scheduler(
            base_value=1.0, final_value=0.1, epochs=10, warmup_epochs=2.0, iter_per_epoch=5
        )
        self.assertEqual(len(schedule), 50)  # 10 epochs * 5 iter/epoch

        warmup_values = schedule[:10]
        self.assertAlmostEqual(warmup_values[0], 0.0)
        self.assertAlmostEqual(warmup_values[-1], 0.9)

        self.assertAlmostEqual(schedule[10], 1.0)
        self.assertAlmostEqual(schedule[-1], 0.1, places=2)

        # Test fractional warmup epochs
        schedule = training_utils.cosine_scheduler(
            base_value=1.0, final_value=0.0, epochs=2, warmup_epochs=0.5, iter_per_epoch=10
        )
        self.assertEqual(len(schedule), 20)

        warmup_values = schedule[:5]
        self.assertAlmostEqual(warmup_values[0], 0.0)
        self.assertTrue(warmup_values[-1] < 1.0)

        # Test schedule with zero warmup
        schedule = training_utils.cosine_scheduler(
            base_value=1.0, final_value=0.0, epochs=5, warmup_epochs=0.0, iter_per_epoch=10
        )
        self.assertEqual(len(schedule), 50)
        self.assertAlmostEqual(schedule[0], 1.0)
        self.assertAlmostEqual(schedule[-1], 0.0, places=2)

        # Test cosine_fraction=0.5 results in shallower decay (ends at midpoint)
        schedule_half = training_utils.cosine_scheduler(
            base_value=1.0, final_value=0.0, epochs=5, warmup_epochs=0.0, iter_per_epoch=10, cosine_fraction=0.5
        )
        self.assertEqual(len(schedule_half), 50)
        self.assertAlmostEqual(schedule_half[0], 1.0)
        self.assertAlmostEqual(schedule_half[-1], 0.515, places=2)
        for v in schedule_half:
            self.assertGreater(v, 0.5)

        # Test cosine_fraction < 1 always decays less than cosine_fraction=1
        schedule_full = training_utils.cosine_scheduler(
            base_value=1.0, final_value=0.0, epochs=5, warmup_epochs=0.0, iter_per_epoch=10, cosine_fraction=1.0
        )
        for v_half, v_full in zip(schedule_half, schedule_full):
            self.assertGreaterEqual(v_half, v_full)

    def test_freeze_batchnorm2d(self) -> None:
        model = torch.nn.Sequential(
            torch.nn.Linear(1, 2),
            torch.nn.BatchNorm1d(2),
            torch.nn.Linear(2, 1, bias=False),
        )
        model = training_utils.freeze_batchnorm2d(model)
        self.assertIsInstance(model[1], torch.nn.BatchNorm1d)  # 1d batchnorm should not change

        model = ResNeXt(3, 2, config={"units": [3, 4, 6, 3]})
        model = training_utils.freeze_batchnorm2d(model)
        for m in model.modules():
            self.assertNotIsInstance(m, torch.nn.BatchNorm2d)

    def test_disable_dropout(self) -> None:
        model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 8, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(8),
            torch.nn.Sequential(
                torch.nn.Dropout(p=0.5),
                torch.nn.Dropout2d(p=0.5),
                StochasticDepth(0.5, mode="row"),
                DropBlock2d(p=0.5, block_size=3),
            ),
        )
        state_dict_keys = list(model.state_dict().keys())

        training_utils.disable_dropout(model)
        model.train()

        for m in model[2]:
            self.assertEqual(m.p, 0.0)

        # Mode and checkpoint structure must not change
        self.assertTrue(all(m.training for m in model.modules()))
        self.assertListEqual(list(model.state_dict().keys()), state_dict_keys)

        # Deterministic output, while the BatchNorm statistics are still updated
        x = torch.randn(4, 3, 16, 16)
        torch.testing.assert_close(model(x), model(x), rtol=0, atol=0)
        self.assertEqual(model[1].num_batches_tracked.item(), 2)

    def test_replace_module(self) -> None:
        model = torch.nn.Sequential(
            torch.nn.Linear(1, 2),
            torch.nn.BatchNorm1d(2),
            torch.nn.Sequential(
                torch.nn.Linear(1, 2),
                torch.nn.ReLU(),
            ),
            torch.nn.Linear(2, 1, bias=False),
        )
        model = training_utils.replace_module(model, torch.nn.Linear, torch.nn.GELU)
        gelu_count = 0
        for m in model.modules():
            self.assertNotIsInstance(m, torch.nn.Linear)
            if isinstance(m, torch.nn.GELU):
                gelu_count += 1

        self.assertEqual(gelu_count, 3)


class TestMasking(unittest.TestCase):
    def test_mask_token_omission(self) -> None:
        x = torch.arange(1, 65)
        x = x.reshape(1, -1, 1).expand(2, -1, 80)

        N, L, D = x.size()  # batch, length, dim
        h = int(math.sqrt(L))
        w = h
        mask, ids_keep, ids_restore = masking.uniform_mask(N, h, w, mask_ratio=0.75, device=x.device)
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # Test x masked
        self.assertEqual(x_masked.size(0), x.size(0))
        self.assertEqual(x_masked.size(1), 16)
        self.assertEqual(x_masked.size(2), x.size(2))

        # Test mask
        self.assertEqual(mask.ndim, 2)
        self.assertEqual(mask.size(0), x.size(0))
        self.assertEqual(mask.size(1), x.size(1))
        self.assertEqual((mask == 0).sum().item(), x.size(0) * 16)
        self.assertNotEqual(mask.dtype, torch.bool)

        # Test ids
        self.assertEqual(ids_keep.size(0), x.size(0))
        self.assertEqual(ids_keep.size(1), 16)
        self.assertEqual(ids_restore.size(0), x.size(0))
        self.assertEqual(ids_restore.size(1), x.size(1))

    def test_mask_tensor(self) -> None:
        x = torch.rand(2, 8, 8, 80)
        mask = masking.uniform_mask(2, 4, 4, mask_ratio=0.5, device=x.device)[0]
        x_masked = masking.mask_tensor(x, mask, channels_last=True, patch_factor=2)

        # Test x masked
        self.assertEqual(x_masked.size(), x.size())

        # Test mask
        expected_size = x.size(1) // 2 * x.size(2) // 2
        self.assertEqual(mask.ndim, 2)
        self.assertEqual(mask.size(0), x.size(0))
        self.assertEqual(mask.size(1), expected_size)
        self.assertEqual((mask == 0).sum().item(), x.size(0) * expected_size // 2)
        self.assertNotEqual(mask.dtype, torch.bool)

        # Test mask token
        mask_token = torch.zeros(1, 1, 1, 80) * 2
        mask = masking.uniform_mask(2, 8, 8, mask_ratio=1.0, device=x.device)[0]
        x_masked = masking.mask_tensor(x, mask, channels_last=True, mask_token=mask_token)
        self.assertEqual(x_masked.size(), x.size())

        x_masked = x_masked.reshape(-1, 80)
        mask_token = mask_token.squeeze()
        for masked_token in x_masked:
            torch.testing.assert_close(masked_token, mask_token)

    def test_mask_tokens(self) -> None:
        x = torch.rand(2, 8, 80)
        mask = masking.uniform_mask(2, 2, 4, mask_ratio=0.5, device=x.device)[0]
        x_masked = masking.mask_tokens(x, mask)

        torch.testing.assert_close(x_masked[mask == 0], x[mask == 0])
        torch.testing.assert_close(x_masked[mask == 1], torch.zeros_like(x_masked[mask == 1]))

        mask_token = torch.rand(1, 1, 1, 80)
        x_masked = masking.mask_tokens(x, mask, mask_token=mask_token)
        expected_mask_tokens = mask_token.reshape(1, 80).expand((mask == 1).sum(), -1)
        torch.testing.assert_close(x_masked[mask == 1], expected_mask_tokens)

    def test_uniform_mask_block(self) -> None:
        batch_size = 2
        h = 8
        w = 8
        min_mask_size = 2
        mask_ratio = 0.75

        mask, ids_keep, ids_restore = masking.uniform_mask(
            batch_size, h, w, mask_ratio=mask_ratio, min_mask_size=min_mask_size
        )

        # Test output shapes
        seq_len = h * w
        h_coarse = h // min_mask_size
        w_coarse = w // min_mask_size
        seq_len_coarse = h_coarse * w_coarse
        len_keep_coarse = int(seq_len_coarse * (1 - mask_ratio))
        len_keep = len_keep_coarse * (min_mask_size**2)

        self.assertEqual(mask.shape, (batch_size, seq_len))
        self.assertEqual(ids_keep.shape, (batch_size, len_keep))
        self.assertEqual(ids_restore.shape, (batch_size, seq_len))

        # Test that mask has block structure (2x2 blocks should have same value)
        mask_2d = mask.reshape(batch_size, h, w)
        for b in range(batch_size):
            for i in range(0, h, min_mask_size):
                for j in range(0, w, min_mask_size):
                    block = mask_2d[b, i : i + min_mask_size, j : j + min_mask_size]
                    # All values in the block should be the same
                    self.assertTrue(torch.all(block == block[0, 0]))

        # Test number of kept tokens
        self.assertEqual((mask == 0).sum().item(), batch_size * len_keep)

    def test_generate_naflex_masks(self) -> None:
        calls: list[tuple[int, int, int]] = []

        def mask_generator(batch_size: int, grid_h: int, grid_w: int) -> torch.Tensor:
            calls.append((batch_size, grid_h, grid_w))
            mask = torch.zeros((batch_size, grid_h, grid_w))
            mask[:, :, -1] = 1

            return mask.flatten(1)

        grid_sizes = torch.tensor([[2, 3], [1, 4], [2, 3]])
        masks = masking.generate_naflex_masks(3, grid_sizes, mask_generator)

        expected_masks = torch.tensor(
            [
                [0, 0, 1, 0, 0, 1],
                [0, 0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0, 1],
            ],
            dtype=masks.dtype,
        )
        torch.testing.assert_close(masks, expected_masks)
        self.assertCountEqual(calls, [(2, 2, 3), (1, 1, 4)])

    def test_get_ids_keep(self) -> None:
        mask = torch.tensor(
            [
                [0, 1, 1, 0],
                [1, 0, 0, 1],
            ]
        )
        ids_keep = masking.get_ids_keep(mask)
        torch.testing.assert_close(ids_keep, torch.tensor([[0, 3], [1, 2]]))

    def test_uniform_masking(self) -> None:
        generator = masking.UniformMasking((8, 8), mask_ratio=0.25)
        mask = generator(2)
        self.assertEqual((mask == 0).sum().item(), 96)
        self.assertNotEqual(mask.dtype, torch.bool)

        mask = generator(8)
        self.assertEqual((mask == 0).sum().item(), 384)
        self.assertNotEqual(mask.dtype, torch.bool)

    def test_uniform_masking_naflex(self) -> None:
        batch_size = 4
        mask_ratio = 0.5
        min_mask_size = 2
        grid_sizes = torch.tensor([[12, 12], [14, 10], [8, 18], [14, 10]])
        generator = masking.UniformMasking((12, 12), mask_ratio, min_mask_size=min_mask_size)
        masks = generator(batch_size, grid_sizes=grid_sizes)

        self.assertEqual(masks.size(), (batch_size, 144))
        self.assertNotEqual(masks.dtype, torch.bool)
        for sample_idx, (grid_h, grid_w) in enumerate(grid_sizes.tolist()):
            seq_len = grid_h * grid_w
            sample_mask = masks[sample_idx, :seq_len]
            coarse_seq_len = (grid_h // min_mask_size) * (grid_w // min_mask_size)
            expected_kept = int(coarse_seq_len * (1 - mask_ratio)) * (min_mask_size**2)

            self.assertEqual((sample_mask == 0).sum().item(), expected_kept)
            self.assertEqual(masks[sample_idx, seq_len:].count_nonzero().item(), 0)

            mask_2d = sample_mask.reshape(grid_h, grid_w)
            for i in range(0, grid_h, min_mask_size):
                for j in range(0, grid_w, min_mask_size):
                    block = mask_2d[i : i + min_mask_size, j : j + min_mask_size]
                    self.assertTrue(torch.all(block == block[0, 0]))

    def test_block_masking(self) -> None:
        generator = masking.BlockMasking((8, 8), 0, 0, 0.66, 1.5)
        mask = generator(1)
        self.assertEqual((mask == 0).sum().item(), 64)

        mask = generator(4)
        self.assertEqual((mask == 0).sum().item(), 4 * 64)

        generator = masking.BlockMasking((8, 8), 0, 32, 0.66, 1.5)
        mask = generator(1)
        self.assertGreaterEqual((mask == 0).sum().item(), 32)

    def test_block_masking_naflex(self) -> None:
        self.addCleanup(random.setstate, random.getstate())
        random.seed(0)

        grid_sizes = torch.tensor([[8, 8], [4, 8], [1, 16], [8, 8]])
        generator = masking.BlockMasking((8, 8), 1, 4, 0.33, 3.33, min_masking_patches=4)
        masks = generator(4, grid_sizes=grid_sizes)

        self.assertEqual(masks.size(), (4, 64))
        self.assertNotEqual(masks.dtype, torch.bool)
        for sample_mask, (grid_h, grid_w), expected_masked in zip(masks, grid_sizes.tolist(), [4, 2, 1, 4]):
            seq_len = grid_h * grid_w
            self.assertEqual(sample_mask[:seq_len].count_nonzero().item(), expected_masked)
            self.assertEqual(sample_mask[seq_len:].count_nonzero().item(), 0)

    def test_fixed_size_block_masking(self) -> None:
        generator = masking.FixedSizeBlockMasking(
            (8, 12), mask_ratio=0.75, block_size=3, mask_ratio_adjust=0.1, inverse_mask=True
        )
        mask = generator(4)
        self.assertEqual(mask.size(), (4, 96))
        self.assertEqual((mask == 1).sum().item(), 4 * 72)
        self.assertEqual((mask == 0).sum().item(), 4 * 24)

    def test_roll_block_masking(self) -> None:
        generator = masking.RollBlockMasking((8, 8), 64)
        mask = generator(1)
        self.assertEqual((mask == 1).sum().item(), 64)

        mask = generator(4)
        self.assertEqual((mask == 1).sum().item(), 4 * 64)

        generator = masking.RollBlockMasking((8, 8), 32)
        mask = generator(1)
        self.assertGreaterEqual((mask == 0).sum().item(), 32)

        generator = masking.RollBlockMasking((8, 8), 0)
        mask = generator(1)
        self.assertGreaterEqual((mask == 0).sum().item(), 64)

    def test_inverse_roll_block_masking(self) -> None:
        generator = masking.InverseRollBlockMasking((8, 8), 64)
        mask = generator(1)
        self.assertEqual((mask == 1).sum().item(), 64)

        mask = generator(4)
        self.assertEqual((mask == 1).sum().item(), 4 * 64)

        generator = masking.InverseRollBlockMasking((8, 8), 32)
        mask = generator(1)
        self.assertEqual((mask == 1).sum().item(), 32)
        self.assertEqual((mask == 0).sum().item(), 32)

        generator = masking.InverseRollBlockMasking((8, 8), 0)
        mask = generator(1)
        self.assertEqual((mask == 0).sum().item(), 64)

    def test_inverse_roll_block_masking_naflex(self) -> None:
        grid_sizes = torch.tensor([[1, 1], [3, 5], [4, 4], [1, 7], [8, 8]])
        generator = masking.InverseRollBlockMasking((8, 8), 32)
        masks = generator(5, grid_sizes=grid_sizes)

        self.assertEqual(masks.size(), (5, 64))
        for sample_mask, (grid_h, grid_w), expected_masked in zip(masks, grid_sizes.tolist(), [1, 7, 8, 3, 32]):
            seq_len = grid_h * grid_w
            self.assertEqual(sample_mask[:seq_len].count_nonzero().item(), expected_masked)
            self.assertEqual(sample_mask[seq_len:].count_nonzero().item(), 0)

        for num_masking_patches, expected_masked in [(0, 0), (64, 15)]:
            generator = masking.InverseRollBlockMasking((8, 8), num_masking_patches)
            mask = generator(1, grid_sizes=torch.tensor([[3, 5]]))
            self.assertEqual(mask.count_nonzero().item(), expected_masked)
