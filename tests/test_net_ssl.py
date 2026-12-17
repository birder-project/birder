# pylint: disable=too-many-lines

import copy
import logging
import unittest

import torch
import torch.nn.functional as F

from birder.common import masking
from birder.common.lib import env_bool
from birder.conf.settings import DEFAULT_NUM_CHANNELS
from birder.model_registry import registry
from birder.net.ssl import barlow_twins
from birder.net.ssl import byol
from birder.net.ssl import capi
from birder.net.ssl import capi_dino
from birder.net.ssl import data2vec
from birder.net.ssl import data2vec2
from birder.net.ssl import dino_v1
from birder.net.ssl import dino_v2
from birder.net.ssl import franca
from birder.net.ssl import i_jepa
from birder.net.ssl import ibot
from birder.net.ssl import lejepa
from birder.net.ssl import mmcr
from birder.net.ssl import nepa
from birder.net.ssl import simclr
from birder.net.ssl import simdino_v2
from birder.net.ssl import sscd
from birder.net.ssl import vicreg
from birder.net.ssl.base import combine_moe_training_outputs

logging.disable(logging.CRITICAL)


class TestNetSSL(unittest.TestCase):
    def test_barlow_twins(self) -> None:
        batch_size = 4
        backbone = registry.net_factory("resnet_v1_18", 0)
        backbone_state = copy.deepcopy(backbone.state_dict())
        net = barlow_twins.BarlowTwins(backbone, config={"projector_sizes": [512, 512, 512], "off_lambda": 0.005})

        # SSL construction must not replace the backbone or modify its state
        self.assertIs(net.backbone, backbone)
        ssl_backbone_state = net.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: (
                    f"Barlow Twins modified backbone state '{name}' during construction:\n{msg}"
                ),
            )

        del backbone_state

        # Test network
        out = net(
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 128, 128)),
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 128, 128)),
        )
        self.assertFalse(torch.isnan(out).any())
        self.assertEqual(out.ndim, 0)

    def test_barlow_twins_naflex(self) -> None:
        batch_size = 4
        patch_size = 4
        backbone = registry.net_factory(
            "naflex_vit_t16",
            0,
            config={
                "patch_size": patch_size,
                "num_layers": 2,
                "num_heads": 2,
                "hidden_dim": 16,
                "mlp_dim": 32,
                "drop_path_rate": 0.0,
            },
            size=(16, 16),
        )
        net = barlow_twins.BarlowTwins(backbone, config={"projector_sizes": [32, 32, 32], "off_lambda": 0.005})
        net.eval()

        patch_dim = DEFAULT_NUM_CHANNELS * patch_size**2
        patches1 = torch.rand((batch_size, 6, patch_dim))
        grid_sizes1 = torch.tensor([[2, 2], [2, 3], [3, 2], [1, 4]])
        valid_mask1 = torch.arange(6).unsqueeze(0) < grid_sizes1.prod(dim=1, keepdim=True)
        patches2 = torch.rand((batch_size, 8, patch_dim))
        grid_sizes2 = torch.tensor([[2, 4], [4, 2], [3, 2], [2, 2]])
        valid_mask2 = torch.arange(8).unsqueeze(0) < grid_sizes2.prod(dim=1, keepdim=True)

        with torch.inference_mode():
            out = net(
                patches1,
                patches2,
                grid_sizes1=grid_sizes1,
                valid_mask1=valid_mask1,
                grid_sizes2=grid_sizes2,
                valid_mask2=valid_mask2,
            )

            changed_patches1 = patches1.clone()
            changed_patches1[~valid_mask1] = torch.rand_like(changed_patches1[~valid_mask1])
            changed_patches2 = patches2.clone()
            changed_patches2[~valid_mask2] = torch.rand_like(changed_patches2[~valid_mask2])
            changed_out = net(
                changed_patches1,
                changed_patches2,
                grid_sizes1=grid_sizes1,
                valid_mask1=valid_mask1,
                grid_sizes2=grid_sizes2,
                valid_mask2=valid_mask2,
            )

        self.assertTrue(torch.isfinite(out).all().item())
        self.assertEqual(out.ndim, 0)
        torch.testing.assert_close(changed_out, out)

    def test_barlow_twins_moe_training_output(self) -> None:
        batch_size = 8
        size = (32, 32)
        backbone = registry.net_factory(
            "vit_moe_t16_4e1s1p_2k_last1o1",
            0,
            config={
                "num_layers": 2,
                "num_heads": 2,
                "hidden_dim": 16,
                "mlp_dim": 32,
                "drop_path_rate": 0.0,
                "moe_expert_width": 8,
                "moe_last_n_layers": 1,
            },
            size=size,
        )
        net = barlow_twins.BarlowTwins(
            backbone,
            config={"projector_sizes": [16, 16, 16], "off_lambda": 0.005},
        )
        net.train()

        loss, moe_training_output = net(
            torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *size),
            torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *size),
            return_moe_training_output=True,
        )

        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(loss.ndim, 0)
        for value in moe_training_output.values():
            self.assertTrue(torch.isfinite(value).all().item())

        seq_len = (size[0] // backbone.max_stride) * (size[1] // backbone.max_stride)
        self.assertEqual(moe_training_output["auxiliary_loss"].ndim, 0)
        self.assertEqual(moe_training_output["expert_loads"].size(), (1, 4))
        self.assertEqual(moe_training_output["expert_loads"].sum(), batch_size * 2 * seq_len * 2)

        (loss + moe_training_output["auxiliary_loss"]).backward()
        router_grad = backbone.encoder.block[0].mlp.router.gate.weight.grad
        self.assertIsNotNone(router_grad)
        self.assertTrue(torch.isfinite(router_grad).all().item())

    def test_byol(self) -> None:
        batch_size = 2
        backbone = registry.net_factory("resnet_v1_18", 0)
        backbone_state = copy.deepcopy(backbone.state_dict())
        net = byol.BYOL(backbone, config={"projection_size": 64, "projection_hidden_size": 128})

        # SSL construction must not replace the backbone or modify its state
        self.assertIs(net.backbone, backbone)
        self.assertIs(net.online_encoder.backbone, backbone)
        self.assertIsNot(net.target_encoder.backbone, backbone)
        ssl_backbone_state = net.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: f"BYOL modified backbone state '{name}' during construction:\n{msg}",
            )

        del backbone_state

        # Test network
        out = net(torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 96, 96)))
        self.assertFalse(torch.isnan(out).any())
        self.assertEqual(out.ndim, 0)

    def test_byol_moe_training_output(self) -> None:
        batch_size = 8
        size = (32, 32)
        backbone = registry.net_factory(
            "vit_moe_t16_4e1s1p_2k_last1o1",
            0,
            config={
                "num_layers": 2,
                "num_heads": 2,
                "hidden_dim": 16,
                "mlp_dim": 32,
                "drop_path_rate": 0.0,
                "moe_expert_width": 8,
                "moe_last_n_layers": 1,
            },
            size=size,
        )
        net = byol.BYOL(backbone, config={"projection_size": 16, "projection_hidden_size": 32})
        net.train()

        loss, moe_training_output = net(
            torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *size),
            return_moe_training_output=True,
        )

        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(loss.ndim, 0)
        for value in moe_training_output.values():
            self.assertTrue(torch.isfinite(value).all().item())

        seq_len = (size[0] // backbone.max_stride) * (size[1] // backbone.max_stride)
        self.assertEqual(moe_training_output["auxiliary_loss"].ndim, 0)
        self.assertEqual(moe_training_output["expert_loads"].size(), (1, 4))
        self.assertEqual(moe_training_output["expert_loads"].sum(), batch_size * seq_len * 2)

        (loss + moe_training_output["auxiliary_loss"]).backward()
        router_grad = backbone.encoder.block[0].mlp.router.gate.weight.grad
        self.assertIsNotNone(router_grad)
        self.assertTrue(torch.isfinite(router_grad).all().item())

    def test_capi(self) -> None:
        batch_size = 4
        size = (192, 192)
        num_clusters = 320
        backbone = registry.net_factory("vit_s16", 0, size=size)
        input_size = (size[0] // backbone.max_stride, size[1] // backbone.max_stride)
        seq_len = input_size[0] * input_size[1]
        n_masked = int(seq_len * 0.65)
        prediction_subsampling = 0.05

        backbone_state = copy.deepcopy(backbone.state_dict())
        teacher = capi.CAPITeacher(
            backbone,
            config={
                "num_clusters": num_clusters,
                "bias": True,
                "n_sk_iter": 3,
                "target_temp": 0.06,
                "pred_temp": 0.12,
                "sk_mode": "position-wise",
            },
        )

        # SSL construction must not replace the backbone or modify its state
        self.assertIs(teacher.backbone, backbone)
        ssl_backbone_state = teacher.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: f"CAPI teacher modified backbone state '{name}' during construction:\n{msg}",
            )

        del backbone_state

        backbone_state = copy.deepcopy(backbone.state_dict())
        student = capi.CAPIStudent(
            backbone,
            config={
                "decoder_layers": 4,
                "decoder_dim": 256,
                "decoder_drop_path_rate": 0.2,
                "num_clusters": num_clusters,
            },
        )

        # SSL construction must not replace the backbone or modify its state
        self.assertIs(student.backbone, backbone)
        ssl_backbone_state = student.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: f"CAPI student modified backbone state '{name}' during construction:\n{msg}",
            )

        del backbone_state

        mask_generator = masking.InverseRollBlockMasking(input_size, n_masked)

        masks = mask_generator(batch_size)
        ids_keep = masking.get_ids_keep(masks)
        n_predict = int(n_masked * prediction_subsampling)
        predict_indices = masking.get_random_masked_indices(masks, n_predict)
        masks = masking.mask_from_indices(predict_indices, seq_len)

        x = torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *size)
        # all_ids = torch.arange(input_size[0] * input_size[1]).unsqueeze(0).repeat(batch_size, 1)

        #
        # Simulate a full step
        #

        # Teacher
        selected_assignments, clustering_loss = teacher(x, None, predict_indices)
        self.assertFalse(torch.isnan(clustering_loss).any())
        self.assertFalse(torch.isnan(selected_assignments).any())
        self.assertEqual(selected_assignments.size(), (batch_size * n_predict, num_clusters))

        # Student
        pred = student(x, ids_keep, predict_indices)
        self.assertEqual(pred.size(), (masks.count_nonzero().item(), num_clusters))
        self.assertFalse(torch.isnan(pred).any())

        # Loss
        loss = -torch.sum(selected_assignments * F.log_softmax(pred / 0.12, dim=-1), dim=-1)
        self.assertFalse(torch.isnan(loss.sum() / len(loss)).any())
        self.assertEqual(loss.sum().ndim, 0)

        # Test with Hiera backbone
        backbone = registry.net_factory("hiera_tiny", 0, size=size)
        input_size = (size[0] // backbone.max_stride, size[1] // backbone.max_stride)
        seq_len = input_size[0] * input_size[1]
        n_masked = int(seq_len * 0.65)
        prediction_subsampling = 0.05

        teacher = capi.CAPITeacher(
            backbone,
            config={
                "num_clusters": num_clusters,
                "bias": True,
                "n_sk_iter": 3,
                "target_temp": 0.06,
                "pred_temp": 0.12,
                "sk_mode": "position-wise",
            },
        )
        student = capi.CAPIStudent(
            backbone,
            config={
                "decoder_layers": 4,
                "decoder_dim": 256,
                "decoder_drop_path_rate": 0.2,
                "num_clusters": num_clusters,
            },
        )
        mask_generator = masking.InverseRollBlockMasking(input_size, n_masked)

        masks = mask_generator(batch_size)
        ids_keep = masking.get_ids_keep(masks)
        n_predict = int(n_masked * prediction_subsampling)
        predict_indices = masking.get_random_masked_indices(masks, n_predict)
        masks = masking.mask_from_indices(predict_indices, seq_len)

        x = torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *size)

        # Teacher
        selected_assignments, clustering_loss = teacher(x, None, predict_indices)
        self.assertFalse(torch.isnan(clustering_loss).any())
        self.assertFalse(torch.isnan(selected_assignments).any())
        self.assertEqual(selected_assignments.size(), (batch_size * n_predict, num_clusters))

        # Student
        pred = student(x, ids_keep, predict_indices)
        self.assertEqual(pred.size(), (masks.count_nonzero().item(), num_clusters))
        self.assertFalse(torch.isnan(pred).any())

        # Test with global Sinkhorn Knopp
        backbone = registry.net_factory("vit_s16", 0, size=size)
        input_size = (size[0] // backbone.max_stride, size[1] // backbone.max_stride)
        seq_len = input_size[0] * input_size[1]
        n_masked = int(seq_len * 0.65)
        prediction_subsampling = 0.05

        teacher = capi.CAPITeacher(
            backbone,
            config={
                "num_clusters": num_clusters,
                "bias": True,
                "n_sk_iter": 3,
                "target_temp": 0.06,
                "pred_temp": 0.12,
                "sk_mode": "global",
            },
        )
        student = capi.CAPIStudent(
            backbone,
            config={
                "decoder_layers": 4,
                "decoder_dim": 256,
                "decoder_drop_path_rate": 0.2,
                "num_clusters": num_clusters,
            },
        )
        mask_generator = masking.InverseRollBlockMasking(input_size, n_masked)

        masks = mask_generator(batch_size)
        ids_keep = masking.get_ids_keep(masks)
        n_predict = int(n_masked * prediction_subsampling)
        predict_indices = masking.get_random_masked_indices(masks, n_predict)
        masks = masking.mask_from_indices(predict_indices, seq_len)

        x = torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *size)

        # Teacher
        selected_assignments, clustering_loss = teacher(x, None, predict_indices)
        self.assertFalse(torch.isnan(clustering_loss).any())
        self.assertFalse(torch.isnan(selected_assignments).any())
        self.assertEqual(selected_assignments.size(), (batch_size * n_predict, num_clusters))

        # Student
        pred = student(x, ids_keep, predict_indices)
        self.assertEqual(pred.size(), (masks.count_nonzero().item(), num_clusters))
        self.assertFalse(torch.isnan(pred).any())

    def test_capi_moe_training_output(self) -> None:
        batch_size = 8
        size = (32, 32)
        num_clusters = 16
        backbone = registry.net_factory(
            "vit_moe_t16_4e1s1p_2k_last1o1",
            0,
            config={
                "num_layers": 2,
                "num_heads": 2,
                "hidden_dim": 16,
                "mlp_dim": 32,
                "drop_path_rate": 0.0,
                "moe_expert_width": 8,
                "moe_last_n_layers": 1,
            },
            size=size,
        )
        student = capi.CAPIStudent(
            backbone,
            config={
                "decoder_layers": 1,
                "decoder_dim": 32,
                "decoder_drop_path_rate": 0.0,
                "num_clusters": num_clusters,
            },
        )
        student.train()

        ids_keep = torch.tensor([[0, 1]]).repeat(batch_size, 1)
        ids_predict = torch.tensor([[2, 3]]).repeat(batch_size, 1)
        pred, moe_training_output = student(
            torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *size),
            ids_keep,
            ids_predict,
            return_moe_training_output=True,
        )

        self.assertEqual(pred.size(), (batch_size * ids_predict.size(1), num_clusters))
        self.assertTrue(torch.isfinite(pred).all().item())
        for value in moe_training_output.values():
            self.assertTrue(torch.isfinite(value).all().item())

        self.assertEqual(moe_training_output["auxiliary_loss"].ndim, 0)
        self.assertEqual(moe_training_output["expert_loads"].size(), (1, 4))
        self.assertEqual(moe_training_output["expert_loads"].sum(), batch_size * ids_keep.size(1) * 2)

        (pred.square().mean() + moe_training_output["auxiliary_loss"]).backward()
        router_grad = backbone.encoder.block[0].mlp.router.gate.weight.grad
        self.assertIsNotNone(router_grad)
        self.assertTrue(torch.isfinite(router_grad).all().item())

    def test_capi_decoder(self) -> None:
        decoder = capi.Decoder(input_size=(2, 4), embed_dim=32, decoder_dim=32, depth=0, drop_path_rate=0.2)
        ids_predict = torch.tensor([[7, 2, 5], [6, 1, 4]])

        out = decoder.mask_tokens_grid(ids_predict)
        expected = torch.stack([decoder.decoder_pos_embed[0, indices] for indices in ids_predict])
        expected = expected.to(decoder.mask_token.dtype) + decoder.mask_token
        torch.testing.assert_close(out, expected)

        block = capi.CrossAttentionBlock(encoder_dim=32, decoder_dim=32, num_heads=4, mlp_ratio=4.0, drop_path_rate=0.2)
        for module in block.modules():
            if isinstance(module, torch.nn.Linear):
                self.assertIsNone(module.bias)

    def test_capi_queue(self) -> None:
        batch_size = 4
        size = (192, 192)
        num_clusters = 320
        backbone = registry.net_factory("vit_s16", 0, size=size)
        input_size = (size[0] // backbone.max_stride, size[1] // backbone.max_stride)
        seq_len = input_size[0] * input_size[1]
        n_masked = int(seq_len * 0.65)
        prediction_subsampling = 0.05

        teacher = capi.CAPITeacher(
            backbone,
            config={
                "num_clusters": num_clusters,
                "bias": True,
                "n_sk_iter": 3,
                "target_temp": 0.06,
                "pred_temp": 0.12,
                "sk_mode": "position-wise",
                "queue_size": 8,
            },
        )
        student = capi.CAPIStudent(
            backbone,
            config={
                "decoder_layers": 4,
                "decoder_dim": 256,
                "decoder_drop_path_rate": 0.2,
                "num_clusters": num_clusters,
            },
        )
        mask_generator = masking.InverseRollBlockMasking(input_size, n_masked)

        masks = mask_generator(batch_size)
        ids_keep = masking.get_ids_keep(masks)
        n_predict = int(n_masked * prediction_subsampling)
        predict_indices = masking.get_random_masked_indices(masks, n_predict)
        masks = masking.mask_from_indices(predict_indices, seq_len)

        x = torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *size)

        #
        # Simulate a few full steps
        #

        teacher_logits_list = []
        for _ in range(3):
            with torch.no_grad():
                tokens = teacher.backbone.masked_encoding_omission(x, None)["tokens"]
                tokens = teacher.backbone.flatten_features(tokens, include_special_tokens=False)
                head_in = tokens.transpose(0, 1)
                logits = teacher.head.layer(F.normalize(head_in, dim=-1, p=2, eps=1e-7))
                teacher_logits_list.append(logits.detach().clone())
                teacher.head(head_in)

        q = teacher.head.sinkhorn_queue
        assert q is not None

        # Queue state tracing:
        # - After iteration 1: positions 0-3 filled, queue_ptr = 4
        # - After iteration 2: positions 4-7 filled, queue_ptr = 0
        # - After iteration 3: positions 0-3 filled, queue_ptr = 4

        # Leftover from previous run
        self.assertTrue(torch.equal(q.queue[:, 4:8, :], teacher_logits_list[-2]))

        # Start of this run
        self.assertTrue(torch.equal(q.queue[:, :4, :], teacher_logits_list[-1]))

        # Teacher
        selected_assignments, clustering_loss = teacher(x, None, predict_indices)
        self.assertFalse(torch.isnan(clustering_loss).any())
        self.assertFalse(torch.isnan(selected_assignments).any())
        self.assertEqual(selected_assignments.size(), (batch_size * n_predict, num_clusters))

        # Student
        pred = student(x, ids_keep, predict_indices)
        self.assertEqual(pred.size(), (masks.count_nonzero().item(), num_clusters))
        self.assertFalse(torch.isnan(pred).any())

        # Loss
        loss = -torch.sum(selected_assignments * F.log_softmax(pred / 0.12, dim=-1), dim=-1)
        self.assertFalse(torch.isnan(loss.sum() / len(loss)).any())
        self.assertEqual(loss.sum().ndim, 0)

        # Test with global Sinkhorn Knopp
        backbone = registry.net_factory("vit_s16", 0, size=size)
        input_size = (size[0] // backbone.max_stride, size[1] // backbone.max_stride)
        seq_len = input_size[0] * input_size[1]
        n_masked = int(seq_len * 0.65)
        prediction_subsampling = 0.05

        teacher = capi.CAPITeacher(
            backbone,
            config={
                "num_clusters": num_clusters,
                "bias": True,
                "n_sk_iter": 3,
                "target_temp": 0.06,
                "pred_temp": 0.12,
                "sk_mode": "global",
                "queue_size": 2,
            },
        )
        student = capi.CAPIStudent(
            backbone,
            config={
                "decoder_layers": 4,
                "decoder_dim": 256,
                "decoder_drop_path_rate": 0.2,
                "num_clusters": num_clusters,
            },
        )
        mask_generator = masking.InverseRollBlockMasking(input_size, n_masked)

        masks = mask_generator(batch_size)
        ids_keep = masking.get_ids_keep(masks)
        n_predict = int(n_masked * prediction_subsampling)
        predict_indices = masking.get_random_masked_indices(masks, n_predict)
        masks = masking.mask_from_indices(predict_indices, seq_len)

        x = torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *size)

        #
        # Simulate a few full steps
        #

        teacher_logits_list = []
        for _ in range(3):
            with torch.no_grad():
                tokens = teacher.backbone.masked_encoding_omission(x, None)["tokens"]
                tokens = teacher.backbone.flatten_features(tokens, include_special_tokens=False)
                head_in = tokens.transpose(0, 1)
                logits = teacher.head.layer(F.normalize(head_in, dim=-1, p=2, eps=1e-7))
                teacher_logits_list.append(logits.detach().clone())
                teacher.head(head_in)

        q = teacher.head.sinkhorn_queue
        assert q is not None
        logits_flat = teacher_logits_list[-1].flatten(0, -2)
        self.assertTrue(torch.equal(q.queue, logits_flat[-q.queue_size :]))

        # Teacher
        selected_assignments, clustering_loss = teacher(x, None, predict_indices)
        self.assertFalse(torch.isnan(clustering_loss).any())
        self.assertFalse(torch.isnan(selected_assignments).any())
        self.assertEqual(selected_assignments.size(), (batch_size * n_predict, num_clusters))

        # Student
        pred = student(x, ids_keep, predict_indices)
        self.assertEqual(pred.size(), (masks.count_nonzero().item(), num_clusters))
        self.assertFalse(torch.isnan(pred).any())

        # Loss
        loss = -torch.sum(selected_assignments * F.log_softmax(pred / 0.12, dim=-1), dim=-1)
        self.assertFalse(torch.isnan(loss.sum() / len(loss)).any())
        self.assertEqual(loss.sum().ndim, 0)

    def test_capi_queue_resize(self) -> None:
        # Global queue, full and wrapped (queue_ptr = 2)
        entries = torch.randn(8, 4)
        queue = capi.SinkhornQueue(6, position_wise=False, dim=4)
        queue(entries[:4])
        queue(entries[4:])
        state_dict = queue.state_dict()

        # Shrink, the most recent entries are kept
        resized = capi.SinkhornQueue(4, position_wise=False, dim=4)
        resized.load_state_dict(state_dict)
        self.assertTrue(torch.equal(resized.get(), entries[4:]))
        self.assertEqual(resized.queue_ptr.item(), 0)
        self.assertTrue(resized.queue_full.item())

        # Grow, existing entries are kept in chronological order
        resized = capi.SinkhornQueue(10, position_wise=False, dim=4)
        resized.load_state_dict(state_dict)
        self.assertIsNone(resized.get())
        self.assertTrue(torch.equal(resized.queue[:6], entries[2:]))
        self.assertEqual(resized.queue_ptr.item(), 6)
        self.assertFalse(resized.queue_full.item())

        # Position-wise queue, partially filled (queue_ptr = 3)
        entries = torch.randn(3, 3, 4)
        queue = capi.SinkhornQueue(6, position_wise=True, dim=4, seq_len=3)
        queue(entries)
        state_dict = queue.state_dict()

        # Shrink along the queue dimension
        resized = capi.SinkhornQueue(2, position_wise=True, dim=4, seq_len=3)
        resized.load_state_dict(state_dict)
        self.assertTrue(torch.equal(resized.get(), entries[:, 1:]))
        self.assertEqual(resized.queue_ptr.item(), 0)
        self.assertTrue(resized.queue_full.item())

        # Grow, training continues from the resized state
        resized = capi.SinkhornQueue(5, position_wise=True, dim=4, seq_len=3)
        resized.load_state_dict(state_dict)
        self.assertEqual(resized.queue_ptr.item(), 3)
        self.assertFalse(resized.queue_full.item())

        new_entries = torch.randn(3, 2, 4)
        resized(new_entries)
        self.assertTrue(torch.equal(resized.get(), torch.concat([entries, new_entries], dim=1)))

        # Sequence length mismatch is not resized
        with self.assertRaises(RuntimeError):
            capi.SinkhornQueue(4, position_wise=True, dim=4, seq_len=4).load_state_dict(state_dict)

    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_capi_grad_checkpointing(self) -> None:
        batch_size = 1
        size = (64, 64)
        num_clusters = 32
        backbone = registry.net_factory("vit_s32", 0, size=size)
        student = capi.CAPIStudent(
            backbone,
            config={
                "decoder_layers": 1,
                "decoder_dim": 64,
                "decoder_drop_path_rate": 0.2,
                "num_clusters": num_clusters,
            },
        )

        seq_len = (size[0] // backbone.max_stride) * (size[1] // backbone.max_stride)
        ids_keep = torch.arange(seq_len // 2).unsqueeze(0).repeat(batch_size, 1)
        ids_predict = torch.arange(seq_len // 2, seq_len).unsqueeze(0).repeat(batch_size, 1)
        x = torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *size)

        student.eval()
        with torch.no_grad():
            expected = student(x, ids_keep, ids_predict)

        student.set_grad_checkpointing(segments=2)
        out = student(x, ids_keep, ids_predict)

        self.assertEqual(out.size(), expected.size())
        self.assertTrue(torch.allclose(out, expected))
        self.assertTrue(torch.isfinite(out).all().item())

        loss = out.square().mean()
        loss.backward()
        grads = [param.grad for param in student.parameters() if param.grad is not None]
        self.assertGreater(len(grads), 0)
        for grad in grads:
            self.assertTrue(torch.isfinite(grad).all().item())

    def test_capi_sk_no_mutation(self) -> None:
        # Global with queue
        head = capi.OnlineClustering(
            16, 32, bias=True, n_sk_iter=3, target_temp=0.06, pred_temp=0.12, position_wise_sk=False, queue_size=4
        )
        for _ in range(3):
            x = torch.randn(4, 8, 16)
            x_clone = x.clone()
            head(x)
            self.assertTrue(torch.equal(x, x_clone))

        # Global without queue
        head = capi.OnlineClustering(
            16, 32, bias=True, n_sk_iter=3, target_temp=0.06, pred_temp=0.12, position_wise_sk=False, queue_size=None
        )
        for _ in range(3):
            x = torch.randn(4, 8, 16)
            x_clone = x.clone()
            head(x)
            self.assertTrue(torch.equal(x, x_clone))

        # Position-wise with queue
        head = capi.OnlineClustering(
            16,
            32,
            bias=True,
            n_sk_iter=3,
            target_temp=0.06,
            pred_temp=0.12,
            position_wise_sk=True,
            queue_size=4,
            seq_len=4,
        )
        for _ in range(3):
            x = torch.randn(4, 8, 16)
            x_clone = x.clone()
            head(x)
            self.assertTrue(torch.equal(x, x_clone))

        # Position-wise without queue
        head = capi.OnlineClustering(
            16, 32, bias=True, n_sk_iter=3, target_temp=0.06, pred_temp=0.12, position_wise_sk=True, queue_size=None
        )
        for _ in range(3):
            x = torch.randn(4, 8, 16)
            x_clone = x.clone()
            head(x)
            self.assertTrue(torch.equal(x, x_clone))

    def test_capi_dino(self) -> None:
        batch_size = 4
        size = (192, 192)
        num_clusters = 320
        dino_out_dim = 1024
        backbone = registry.net_factory("vit_s16", 0, size=size)
        input_size = (size[0] // backbone.max_stride, size[1] // backbone.max_stride)
        seq_len = input_size[0] * input_size[1]
        n_masked = int(seq_len * 0.65)
        n_predict = int(n_masked * 0.05)

        config = {
            "decoder_layers": 4,
            "decoder_dim": 256,
            "decoder_drop_path_rate": 0.2,
            "num_clusters": num_clusters,
            "bias": True,
            "n_sk_iter": 3,
            "target_temp": 0.06,
            "pred_temp": 0.12,
            "sk_mode": "position-wise",
            "dino_out_dim": dino_out_dim,
            "use_bn": False,
            "num_layers": 3,
            "hidden_dim": 256,
            "head_bottleneck_dim": 128,
        }
        backbone_state = copy.deepcopy(backbone.state_dict())
        teacher = capi_dino.CAPI_DINOTeacher(backbone, config=config)

        # SSL construction must not replace the backbone or modify its state
        self.assertIs(teacher.backbone, backbone)
        ssl_backbone_state = teacher.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: (
                    f"CAPI-DINO teacher modified backbone state '{name}' during construction:\n{msg}"
                ),
            )

        del backbone_state

        backbone_state = copy.deepcopy(backbone.state_dict())
        student = capi_dino.CAPI_DINOStudent(backbone, config=config)

        # SSL construction must not replace the backbone or modify its state
        self.assertIs(student.backbone, backbone)
        ssl_backbone_state = student.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: (
                    f"CAPI-DINO student modified backbone state '{name}' during construction:\n{msg}"
                ),
            )

        del backbone_state

        dino_loss = dino_v2.DINOLoss(dino_out_dim, student_temp=0.1, center_momentum=0.9)

        mask_generator = masking.InverseRollBlockMasking(input_size, n_masked)
        masks = mask_generator(batch_size)
        ids_keep = masking.get_ids_keep(masks)
        predict_indices = masking.get_random_masked_indices(masks, n_predict)
        predict_mask = masking.mask_from_indices(predict_indices, seq_len)

        x = torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *size)

        selected_assignments, clustering_loss, teacher_global_logits = teacher(x, None, predict_indices)
        patch_logits, student_global_logits = student(x, ids_keep, predict_indices)

        self.assertFalse(torch.isnan(clustering_loss).any())
        self.assertFalse(torch.isnan(selected_assignments).any())
        self.assertFalse(torch.isnan(teacher_global_logits).any())
        self.assertFalse(torch.isnan(patch_logits).any())
        self.assertFalse(torch.isnan(student_global_logits).any())

        self.assertEqual(selected_assignments.size(), (batch_size * n_predict, num_clusters))
        self.assertEqual(teacher_global_logits.size(), (batch_size, dino_out_dim))
        self.assertEqual(patch_logits.size(), (predict_mask.count_nonzero().item(), num_clusters))
        self.assertEqual(student_global_logits.size(), (batch_size, dino_out_dim))

        with torch.no_grad():
            teacher_global_target = dino_loss.softmax_center_teacher(
                teacher_global_logits, teacher_temp=torch.tensor(0.07)
            )

        loss_capi = -torch.sum(selected_assignments * F.log_softmax(patch_logits / 0.12, dim=-1), dim=-1)
        loss_capi = loss_capi.sum() / len(loss_capi)
        loss_dino = dino_loss([student_global_logits], [teacher_global_target])
        self.assertFalse(torch.isnan(loss_capi).any())
        self.assertFalse(torch.isnan(loss_dino).any())
        self.assertEqual(loss_capi.ndim, 0)
        self.assertEqual(loss_dino.ndim, 0)

    def test_capi_dino_moe_training_output(self) -> None:
        batch_size = 8
        size = (32, 32)
        num_clusters = 16
        dino_out_dim = 32
        backbone = registry.net_factory(
            "vit_moe_t16_4e1s1p_2k_last1o1",
            0,
            config={
                "num_layers": 2,
                "num_heads": 2,
                "hidden_dim": 16,
                "mlp_dim": 32,
                "drop_path_rate": 0.0,
                "moe_expert_width": 8,
                "moe_last_n_layers": 1,
            },
            size=size,
        )
        student = capi_dino.CAPI_DINOStudent(
            backbone,
            config={
                "decoder_layers": 1,
                "decoder_dim": 32,
                "decoder_drop_path_rate": 0.0,
                "num_clusters": num_clusters,
                "dino_out_dim": dino_out_dim,
                "use_bn": False,
                "num_layers": 2,
                "hidden_dim": 32,
                "head_bottleneck_dim": 16,
            },
        )
        student.train()

        ids_keep = torch.tensor([[0, 1]]).repeat(batch_size, 1)
        ids_predict = torch.tensor([[2, 3]]).repeat(batch_size, 1)
        patch_logits, global_logits, moe_training_output = student(
            torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *size),
            ids_keep,
            ids_predict,
            return_moe_training_output=True,
        )

        self.assertEqual(patch_logits.size(), (batch_size * ids_predict.size(1), num_clusters))
        self.assertEqual(global_logits.size(), (batch_size, dino_out_dim))
        self.assertTrue(torch.isfinite(patch_logits).all().item())
        self.assertTrue(torch.isfinite(global_logits).all().item())
        for value in moe_training_output.values():
            self.assertTrue(torch.isfinite(value).all().item())

        self.assertEqual(moe_training_output["auxiliary_loss"].ndim, 0)
        self.assertEqual(moe_training_output["expert_loads"].size(), (1, 4))
        self.assertEqual(moe_training_output["expert_loads"].sum(), batch_size * ids_keep.size(1) * 2)

        loss = patch_logits.square().mean() + global_logits.square().mean()
        (loss + moe_training_output["auxiliary_loss"]).backward()
        router_grad = backbone.encoder.block[0].mlp.router.gate.weight.grad
        self.assertIsNotNone(router_grad)
        self.assertTrue(torch.isfinite(router_grad).all().item())

    def test_capi_dino_adjust_size(self) -> None:
        size = (64, 64)
        new_size = (96, 96)
        num_clusters = 32
        config = {
            "decoder_layers": 1,
            "decoder_dim": 64,
            "decoder_drop_path_rate": 0.0,
            "num_clusters": num_clusters,
            "bias": True,
            "n_sk_iter": 3,
            "target_temp": 0.06,
            "pred_temp": 0.12,
            "sk_mode": "position-wise",
            "queue_size": 2,
            "dino_out_dim": 64,
            "use_bn": False,
            "num_layers": 2,
            "hidden_dim": 64,
            "head_bottleneck_dim": 32,
        }
        student = capi_dino.CAPI_DINOStudent(registry.net_factory("vit_s32", 0, size=size), config=config)
        teacher = capi_dino.CAPI_DINOTeacher(registry.net_factory("vit_s32", 0, size=size), config=config)

        queue = teacher.head.sinkhorn_queue
        assert queue is not None
        queue.queue_ptr.fill_(1)
        queue.queue_full.fill_(True)

        student.adjust_size(new_size)
        teacher.adjust_size(new_size)

        input_size = (new_size[0] // student.backbone.max_stride, new_size[1] // student.backbone.max_stride)
        seq_len = input_size[0] * input_size[1]
        self.assertEqual(student.size, new_size)
        self.assertEqual(teacher.size, new_size)
        self.assertEqual(student.decoder.decoder_pos_embed.size(1), seq_len)
        self.assertEqual(queue.queue.size(), (seq_len, queue.queue_size, num_clusters))
        self.assertEqual(queue.queue_ptr.item(), 0)
        self.assertFalse(queue.queue_full.item())

        masks = masking.InverseRollBlockMasking(input_size, num_masking_patches=seq_len // 2)(1)
        ids_keep = masking.get_ids_keep(masks)
        ids_predict = masking.get_random_masked_indices(masks, 1)
        x = torch.rand(1, DEFAULT_NUM_CHANNELS, *new_size)

        selected_assignments, clustering_loss, teacher_global_logits = teacher(x, None, ids_predict)
        patch_logits, student_global_logits = student(x, ids_keep, ids_predict)
        self.assertEqual(selected_assignments.size(), (1, num_clusters))
        self.assertEqual(patch_logits.size(), (1, num_clusters))
        self.assertTrue(torch.isfinite(clustering_loss))
        self.assertTrue(torch.isfinite(teacher_global_logits).all())
        self.assertTrue(torch.isfinite(student_global_logits).all())

    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_capi_dino_grad_checkpointing(self) -> None:
        batch_size = 1
        size = (64, 64)
        num_clusters = 32
        dino_out_dim = 64
        backbone = registry.net_factory("vit_s32", 0, size=size)
        student = capi_dino.CAPI_DINOStudent(
            backbone,
            config={
                "decoder_layers": 1,
                "decoder_dim": 64,
                "decoder_drop_path_rate": 0.2,
                "num_clusters": num_clusters,
                "dino_out_dim": dino_out_dim,
                "use_bn": False,
                "num_layers": 2,
                "hidden_dim": 64,
                "head_bottleneck_dim": 32,
            },
        )

        seq_len = (size[0] // backbone.max_stride) * (size[1] // backbone.max_stride)
        ids_keep = torch.arange(seq_len // 2).unsqueeze(0).repeat(batch_size, 1)
        ids_predict = torch.arange(seq_len // 2, seq_len).unsqueeze(0).repeat(batch_size, 1)
        x = torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *size)

        student.eval()
        with torch.no_grad():
            expected_patch_logits, expected_global_logits = student(x, ids_keep, ids_predict)

        student.set_grad_checkpointing(segments=2)
        patch_logits, global_logits = student(x, ids_keep, ids_predict)

        self.assertEqual(patch_logits.size(), expected_patch_logits.size())
        self.assertEqual(global_logits.size(), expected_global_logits.size())
        self.assertTrue(torch.allclose(patch_logits, expected_patch_logits))
        self.assertTrue(torch.allclose(global_logits, expected_global_logits))
        self.assertTrue(torch.isfinite(patch_logits).all().item())
        self.assertTrue(torch.isfinite(global_logits).all().item())

        loss = patch_logits.square().mean() + global_logits.square().mean()
        loss.backward()
        grads = [param.grad for param in student.parameters() if param.grad is not None]
        self.assertGreater(len(grads), 0)
        for grad in grads:
            self.assertTrue(torch.isfinite(grad).all().item())

    def test_data2vec(self) -> None:
        batch_size = 2
        backbone = registry.net_factory("vit_t16", 0, size=(96, 96))
        backbone_state = copy.deepcopy(backbone.state_dict())
        net = data2vec.Data2Vec(
            backbone, config={"normalize_targets": True, "average_top_k_layers": 6, "loss_beta": 2.0}
        )

        # SSL construction must not replace the backbone or modify its state
        self.assertIs(net.backbone, backbone)
        self.assertIsNot(net.ema_backbone, backbone)
        ssl_backbone_state = net.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: f"Data2Vec modified backbone state '{name}' during construction:\n{msg}",
            )

        del backbone_state

        mask_generator = masking.BlockMasking((96 // backbone.stem_stride, 96 // backbone.stem_stride), 1, 3, 0.66, 1.5)
        masks = mask_generator(batch_size)

        # Test network
        out = net(torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 96, 96)), masks)
        self.assertFalse(torch.isnan(out).any())
        self.assertEqual(out.ndim, 0)

    def test_data2vec_moe_training_output(self) -> None:
        batch_size = 8
        size = (32, 32)
        backbone = registry.net_factory(
            "vit_moe_t16_4e1s1p_2k_last1o1",
            0,
            config={
                "num_layers": 2,
                "num_heads": 2,
                "hidden_dim": 16,
                "mlp_dim": 32,
                "drop_path_rate": 0.0,
                "moe_expert_width": 8,
                "moe_last_n_layers": 1,
            },
            size=size,
        )
        net = data2vec.Data2Vec(
            backbone,
            config={"normalize_targets": True, "average_top_k_layers": 2, "loss_beta": 2.0},
        )
        net.train()
        net.ema_backbone.eval()

        masks = torch.tensor([[0, 1, 0, 1]]).repeat(batch_size, 1)
        loss, moe_training_output = net(
            torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *size),
            masks,
            return_moe_training_output=True,
        )

        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(loss.ndim, 0)
        for value in moe_training_output.values():
            self.assertTrue(torch.isfinite(value).all().item())

        seq_len = (size[0] // backbone.max_stride) * (size[1] // backbone.max_stride)
        self.assertEqual(moe_training_output["auxiliary_loss"].ndim, 0)
        self.assertEqual(moe_training_output["expert_loads"].size(), (1, 4))
        self.assertEqual(moe_training_output["expert_loads"].sum(), batch_size * seq_len * 2)

        (loss + moe_training_output["auxiliary_loss"]).backward()
        router_grad = backbone.encoder.block[0].mlp.router.gate.weight.grad
        self.assertIsNotNone(router_grad)
        self.assertTrue(torch.isfinite(router_grad).all().item())

    def test_data2vec2(self) -> None:
        batch_size = 2
        backbone = registry.net_factory("vit_t16", 0, size=(128, 128))
        backbone_state = copy.deepcopy(backbone.state_dict())
        net = data2vec2.Data2Vec2(
            backbone,
            config={
                "average_top_k_layers": 6,
                "decoder_dim": 128,
                "decoder_kernel_size": 3,
                "decoder_layers": 4,
                "clone_batch": 3,
                "cls_loss_weight": 0.1,
            },
        )

        # SSL construction must not replace the backbone or modify its state
        self.assertIs(net.backbone, backbone)
        self.assertIsNot(net.ema_backbone, backbone)
        ssl_backbone_state = net.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: f"Data2Vec 2.0 modified backbone state '{name}' during construction:\n{msg}",
            )

        del backbone_state

        mask_generator = masking.InverseRollBlockMasking(
            (128 // backbone.stem_stride, 128 // backbone.stem_stride),
            num_masking_patches=32,
            min_aspect=0.66,
            max_aspect=1.5,
        )
        masks = mask_generator(batch_size * 3)

        # Test network
        out = net(torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 128, 128)), masks)
        self.assertFalse(torch.isnan(out).any())
        self.assertEqual(out.ndim, 0)

    def test_data2vec2_moe_training_output(self) -> None:
        batch_size = 4
        clone_batch = 2
        size = (32, 32)
        backbone = registry.net_factory(
            "vit_moe_t16_4e1s1p_2k_last1o1",
            0,
            config={
                "num_layers": 2,
                "num_heads": 2,
                "hidden_dim": 16,
                "mlp_dim": 32,
                "drop_path_rate": 0.0,
                "moe_expert_width": 8,
                "moe_last_n_layers": 1,
            },
            size=size,
        )
        net = data2vec2.Data2Vec2(
            backbone,
            config={
                "average_top_k_layers": 2,
                "decoder_dim": 16,
                "decoder_kernel_size": 3,
                "decoder_layers": 1,
                "clone_batch": clone_batch,
                "cls_loss_weight": 0.1,
            },
        )
        net.train()
        net.ema_backbone.eval()

        masks = torch.tensor([[0, 0, 1, 1]]).repeat(batch_size * clone_batch, 1)
        loss, moe_training_output = net(
            torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *size),
            masks,
            return_moe_training_output=True,
        )

        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(loss.ndim, 0)
        for value in moe_training_output.values():
            self.assertTrue(torch.isfinite(value).all().item())

        num_kept = int((masks[0] == 0).count_nonzero().item())
        self.assertEqual(moe_training_output["auxiliary_loss"].ndim, 0)
        self.assertEqual(moe_training_output["expert_loads"].size(), (1, 4))
        self.assertEqual(
            moe_training_output["expert_loads"].sum(),
            batch_size * clone_batch * num_kept * 2,
        )

        (loss + moe_training_output["auxiliary_loss"]).backward()
        router_grad = backbone.encoder.block[0].mlp.router.gate.weight.grad
        self.assertIsNotNone(router_grad)
        self.assertTrue(torch.isfinite(router_grad).all().item())

    def test_dino_v1(self) -> None:
        batch_size = 4
        backbone = registry.net_factory("resnet_v2_18", 0)
        backbone_state = copy.deepcopy(backbone.state_dict())
        net = dino_v1.DINO_v1(
            backbone,
            config={
                "out_dim": 128,
                "use_bn": True,
                "norm_last_layer": True,
                "num_layers": 3,
                "hidden_dim": 512,
                "bottleneck_dim": 256,
            },
        )

        # SSL construction must not replace the backbone or modify its state
        self.assertIs(net.backbone, backbone)
        ssl_backbone_state = net.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: f"DINO v1 modified backbone state '{name}' during construction:\n{msg}",
            )

        del backbone_state

        # Test network
        out = net(
            [
                torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 128, 128)),
                torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 128, 128)),
                torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 96, 96)),
                torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 96, 96)),
                torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 96, 96)),
                torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 96, 96)),
            ]
        )
        self.assertFalse(torch.isnan(out).any())

        teacher_out = net(
            [
                torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 128, 128)),
                torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 128, 128)),
            ]
        )
        dino_loss = dino_v1.DINOLoss(
            128,
            6,
            warmup_teacher_temp=0.2,
            teacher_temp=0.8,
            warmup_teacher_temp_epochs=10,
            num_epochs=100,
            student_temp=0.5,
            center_momentum=0.99,
        )
        loss = dino_loss(out, teacher_out, epoch=2)
        self.assertFalse(torch.isnan(loss).any())
        self.assertEqual(loss.ndim, 0)

    def test_dino_v1_moe_training_output(self) -> None:
        batch_size = 8
        global_size = (32, 32)
        local_size = (16, 16)
        backbone = registry.net_factory(
            "vit_moe_t16_4e1s1p_2k_last1o1",
            0,
            config={
                "num_layers": 2,
                "num_heads": 2,
                "hidden_dim": 16,
                "mlp_dim": 32,
                "drop_path_rate": 0.0,
                "moe_expert_width": 8,
                "moe_last_n_layers": 1,
            },
            size=global_size,
        )
        backbone.set_dynamic_size()
        net = dino_v1.DINO_v1(
            backbone,
            config={
                "out_dim": 32,
                "use_bn": False,
                "norm_last_layer": False,
                "num_layers": 2,
                "hidden_dim": 32,
                "bottleneck_dim": 16,
            },
        )
        net.train()

        images = [
            torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *global_size),
            torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *global_size),
            torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *local_size),
            torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *local_size),
        ]
        output, moe_training_output = net(images, return_moe_training_output=True)

        self.assertEqual(output.size(), (batch_size * len(images), 32))
        self.assertTrue(torch.isfinite(output).all().item())
        for value in moe_training_output.values():
            self.assertTrue(torch.isfinite(value).all().item())

        global_seq_len = (global_size[0] // backbone.max_stride) * (global_size[1] // backbone.max_stride)
        local_seq_len = (local_size[0] // backbone.max_stride) * (local_size[1] // backbone.max_stride)
        self.assertEqual(moe_training_output["auxiliary_loss"].ndim, 0)
        self.assertEqual(moe_training_output["expert_loads"].size(), (1, 4))
        self.assertEqual(
            moe_training_output["expert_loads"].sum(),
            batch_size * 2 * (2 * global_seq_len + 2 * local_seq_len),
        )

        (output.square().mean() + moe_training_output["auxiliary_loss"]).backward()
        router_grad = backbone.encoder.block[0].mlp.router.gate.weight.grad
        self.assertIsNotNone(router_grad)
        self.assertTrue(torch.isfinite(router_grad).all().item())

    def test_dino_v2(self) -> None:
        batch_size = 4
        size = (192, 192)
        backbone = registry.net_factory("vit_s16", 0, size=size)
        backbone.set_dynamic_size()

        # Without iBOT head
        backbone_state = copy.deepcopy(backbone.state_dict())
        teacher = dino_v2.DINOv2Teacher(
            backbone,
            config={
                "dino_out_dim": 4096,
                "use_bn": False,
                "num_layers": 3,
                "hidden_dim": 2048,
                "head_bottleneck_dim": 256,
                "ibot_separate_head": False,
            },
        )

        # SSL construction must not replace the backbone or modify its state
        self.assertIs(teacher.backbone, backbone)
        ssl_backbone_state = teacher.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: (
                    f"DINO v2 teacher modified backbone state '{name}' during construction:\n{msg}"
                ),
            )

        del backbone_state

        backbone_state = copy.deepcopy(backbone.state_dict())
        student = dino_v2.DINOv2Student(
            backbone,
            config={
                "dino_out_dim": 4096,
                "use_bn": False,
                "num_layers": 3,
                "hidden_dim": 2048,
                "head_bottleneck_dim": 256,
                "ibot_separate_head": False,
            },
        )

        # SSL construction must not replace the backbone or modify its state
        self.assertIs(student.backbone, backbone)
        ssl_backbone_state = student.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: (
                    f"DINO v2 student modified backbone state '{name}' during construction:\n{msg}"
                ),
            )

        del backbone_state

        x = torch.rand(batch_size * 2, DEFAULT_NUM_CHANNELS, *size)
        local_x = torch.rand(batch_size * 4, DEFAULT_NUM_CHANNELS, size[0] // 2, size[1] // 2)
        mask_generator = masking.BlockMasking(
            (size[0] // backbone.stem_stride, size[1] // backbone.stem_stride), 1, 3, 0.66, 1.5
        )
        masks = mask_generator(batch_size * 2)  # Not quite the same, but close enough
        mask_indices_list = masks.flatten().nonzero().flatten()
        upper_bound = len(mask_indices_list) + 16

        with torch.no_grad():
            teacher_embedding_after_head, teacher_masked_patch_tokens_after_head = teacher(
                x, 2, upper_bound=upper_bound, mask_indices_list=mask_indices_list
            )

        student_output = student(x, local_x, masks, upper_bound, mask_indices_list)
        student_global_embedding = student_output["global_embedding"]
        student_global_embedding_after_head = student_output["global_embedding_after_head"]
        student_local_embedding_after_head = student_output["local_embedding_after_head"]
        student_global_masked_patch_tokens_after_head = student_output["global_masked_patch_tokens_after_head"]

        self.assertFalse(torch.isnan(teacher_embedding_after_head).any())
        self.assertEqual(teacher_embedding_after_head.size(), (batch_size * 2, 4096))
        self.assertFalse(torch.isnan(teacher_masked_patch_tokens_after_head).any())
        self.assertEqual(teacher_masked_patch_tokens_after_head.size(), (len(mask_indices_list), 4096))

        self.assertFalse(torch.isnan(student_global_embedding).any())
        self.assertEqual(student_global_embedding.size(), (batch_size * 2, backbone.embedding_size))
        self.assertFalse(torch.isnan(student_global_embedding_after_head).any())
        self.assertEqual(student_global_embedding_after_head.size(), (batch_size * 2, 4096))
        self.assertFalse(torch.isnan(student_local_embedding_after_head).any())
        self.assertEqual(student_local_embedding_after_head.size(), (batch_size * 4, 4096))
        self.assertFalse(torch.isnan(student_global_masked_patch_tokens_after_head).any())
        self.assertEqual(student_global_masked_patch_tokens_after_head.size(), (len(mask_indices_list), 4096))

        # With iBOT head
        teacher = dino_v2.DINOv2Teacher(
            backbone,
            config={
                "dino_out_dim": 4096,
                "use_bn": False,
                "num_layers": 3,
                "hidden_dim": 2048,
                "head_bottleneck_dim": 256,
                "ibot_separate_head": True,
                "ibot_out_dim": 4096,
            },
        )
        student = dino_v2.DINOv2Student(
            backbone,
            config={
                "dino_out_dim": 4096,
                "use_bn": False,
                "num_layers": 3,
                "hidden_dim": 2048,
                "head_bottleneck_dim": 256,
                "ibot_separate_head": True,
                "ibot_out_dim": 4096,
            },
        )

        x = torch.rand(batch_size * 2, DEFAULT_NUM_CHANNELS, *size)
        local_x = torch.rand(batch_size * 4, DEFAULT_NUM_CHANNELS, size[0] // 2, size[1] // 2)
        mask_generator = masking.BlockMasking(
            (size[0] // backbone.stem_stride, size[1] // backbone.stem_stride), 1, 3, 0.66, 1.5
        )
        masks = mask_generator(batch_size * 2)  # Not quite the same, but close enough
        masks = masks.to(torch.long)
        mask_indices_list = masks.flatten().nonzero().flatten()
        upper_bound = len(mask_indices_list) + 16

        with torch.no_grad():
            teacher_embedding_after_head, teacher_masked_patch_tokens_after_head = teacher(
                x, 2, upper_bound=upper_bound, mask_indices_list=mask_indices_list
            )

        student_output = student(x, local_x, masks, upper_bound, mask_indices_list)
        student_global_embedding = student_output["global_embedding"]
        student_global_embedding_after_head = student_output["global_embedding_after_head"]
        student_local_embedding_after_head = student_output["local_embedding_after_head"]
        student_global_masked_patch_tokens_after_head = student_output["global_masked_patch_tokens_after_head"]

        self.assertFalse(torch.isnan(teacher_embedding_after_head).any())
        self.assertEqual(teacher_embedding_after_head.size(), (batch_size * 2, 4096))
        self.assertFalse(torch.isnan(teacher_masked_patch_tokens_after_head).any())
        self.assertEqual(teacher_masked_patch_tokens_after_head.size(), (len(mask_indices_list), 4096))

        self.assertFalse(torch.isnan(student_global_embedding).any())
        self.assertEqual(student_global_embedding.size(), (batch_size * 2, backbone.embedding_size))
        self.assertFalse(torch.isnan(student_global_embedding_after_head).any())
        self.assertEqual(student_global_embedding_after_head.size(), (batch_size * 2, 4096))
        self.assertFalse(torch.isnan(student_local_embedding_after_head).any())
        self.assertEqual(student_local_embedding_after_head.size(), (batch_size * 4, 4096))
        self.assertFalse(torch.isnan(student_global_masked_patch_tokens_after_head).any())
        self.assertEqual(student_global_masked_patch_tokens_after_head.size(), (len(mask_indices_list), 4096))

        # Loss
        dino_loss = dino_v2.DINOLoss(4096, student_temp=0.1, center_momentum=0.9)
        koleo_loss = dino_v2.KoLeoLoss()
        ibot_patch_loss = dino_v2.iBOTPatchLoss(4096, student_temp=0.1, center_momentum=0.9)

        # Loss centering
        teacher_temp = torch.tensor(0.04)
        n_masked_patches = len(mask_indices_list)

        teacher_dino_softmax_centered = dino_loss.softmax_center_teacher(
            teacher_embedding_after_head, teacher_temp=teacher_temp
        ).view(2, -1, *teacher_embedding_after_head.shape[1:])
        dino_loss.update_center(teacher_embedding_after_head)

        teacher_masked_patch_tokens_after_head_d = teacher_masked_patch_tokens_after_head.unsqueeze(0)
        masked_teacher_ibot_softmax_centered = ibot_patch_loss.softmax_center_teacher(
            teacher_masked_patch_tokens_after_head_d[:, :n_masked_patches], teacher_temp=teacher_temp
        )
        masked_teacher_ibot_softmax_centered = masked_teacher_ibot_softmax_centered.squeeze(0)
        ibot_patch_loss.update_center(teacher_masked_patch_tokens_after_head_d[:n_masked_patches])

        self.assertFalse(torch.isnan(teacher_dino_softmax_centered).any())
        self.assertEqual(teacher_dino_softmax_centered.size(), (2, batch_size, 4096))
        self.assertFalse(torch.isnan(masked_teacher_ibot_softmax_centered).any())
        self.assertEqual(masked_teacher_ibot_softmax_centered.size(), (len(mask_indices_list), 4096))

        # Loss centering - Sinkhorn Knopp
        teacher_dino_softmax_centered = dino_loss.sinkhorn_knopp_teacher(
            teacher_embedding_after_head, teacher_temp=teacher_temp
        ).view(2, -1, *teacher_embedding_after_head.shape[1:])

        masked_teacher_ibot_softmax_centered = ibot_patch_loss.sinkhorn_knopp_teacher(
            teacher_masked_patch_tokens_after_head,
            teacher_temp=teacher_temp,
        )

        self.assertFalse(torch.isnan(teacher_dino_softmax_centered).any())
        self.assertEqual(teacher_dino_softmax_centered.size(), (2, batch_size, 4096))
        self.assertFalse(torch.isnan(masked_teacher_ibot_softmax_centered).any())
        self.assertEqual(masked_teacher_ibot_softmax_centered.size(), (len(mask_indices_list), 4096))

        # DINO loss
        loss_dino = dino_loss(student_local_embedding_after_head.chunk(4), teacher_dino_softmax_centered.unbind(0))
        self.assertFalse(torch.isnan(loss_dino).any())
        self.assertEqual(loss_dino.ndim, 0)

        # KoLeo loss
        loss_koleo = sum(koleo_loss(p) for p in student_global_embedding.chunk(2))
        self.assertFalse(torch.isnan(loss_koleo).any())
        self.assertEqual(loss_koleo.ndim, 0)

        # iBOT loss
        masks_weight = (1 / masks.sum(-1).clamp(min=1.0)).unsqueeze(-1).expand_as(masks)[masks.bool()]
        loss_ibot_patch = ibot_patch_loss(
            student_global_masked_patch_tokens_after_head,
            masked_teacher_ibot_softmax_centered,
            student_masks_flat=masks,
            masks_weight=masks_weight,
            n_masked_patches=n_masked_patches,
        )
        self.assertFalse(torch.isnan(loss_ibot_patch).any())
        self.assertEqual(loss_ibot_patch.ndim, 0)

    def test_dino_v2_moe_training_output(self) -> None:
        batch_size = 4
        size = (64, 64)
        backbone = registry.net_factory("vit_vmoe_vs32_8e_2k_last2s2", 0, size=size)
        student = dino_v2.DINOv2Student(
            backbone,
            config={
                "dino_out_dim": 128,
                "use_bn": False,
                "num_layers": 2,
                "hidden_dim": 128,
                "head_bottleneck_dim": 32,
                "ibot_separate_head": False,
            },
        )
        student.train()

        global_crops = torch.rand(batch_size * 2, DEFAULT_NUM_CHANNELS, *size)
        local_crops = torch.rand(batch_size * 2, DEFAULT_NUM_CHANNELS, *size)
        seq_len = (size[0] // backbone.max_stride) * (size[1] // backbone.max_stride)
        masks = torch.zeros(batch_size * 2, seq_len)
        masks[:, :2] = 1.0
        mask_indices_list = masks.flatten().nonzero().flatten()
        upper_bound = len(mask_indices_list) + 4

        outputs = student(global_crops, local_crops, masks, upper_bound, mask_indices_list)
        self.assertEqual(
            set(outputs.keys()),
            {
                "global_embedding",
                "global_embedding_after_head",
                "local_embedding_after_head",
                "global_masked_patch_tokens_after_head",
            },
        )

        outputs_with_aux = student(
            global_crops,
            local_crops,
            masks,
            upper_bound,
            mask_indices_list,
            return_moe_training_output=True,
        )
        self.assertIn("moe_training_output", outputs_with_aux)

        student_global_embedding = outputs_with_aux["global_embedding"]
        student_global_embedding_after_head = outputs_with_aux["global_embedding_after_head"]
        student_local_embedding_after_head = outputs_with_aux["local_embedding_after_head"]
        student_global_masked_patch_tokens_after_head = outputs_with_aux["global_masked_patch_tokens_after_head"]
        moe_training_output = outputs_with_aux["moe_training_output"]
        self.assertFalse(torch.isnan(student_global_embedding).any())
        self.assertEqual(student_global_embedding.size(), (batch_size * 2, backbone.embedding_size))
        self.assertFalse(torch.isnan(student_global_embedding_after_head).any())
        self.assertEqual(student_global_embedding_after_head.size(), (batch_size * 2, 128))
        self.assertFalse(torch.isnan(student_local_embedding_after_head).any())
        self.assertEqual(student_local_embedding_after_head.size(), (batch_size * 2, 128))
        self.assertFalse(torch.isnan(student_global_masked_patch_tokens_after_head).any())
        self.assertEqual(student_global_masked_patch_tokens_after_head.size(), (len(mask_indices_list), 128))
        self.assertFalse(torch.isnan(moe_training_output["auxiliary_loss"]).any())
        self.assertEqual(moe_training_output["auxiliary_loss"].ndim, 0)
        self.assertEqual(moe_training_output["expert_loads"].size(), (0, 0))

    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_dino_v2_grad_checkpointing(self) -> None:
        batch_size = 1
        size = (64, 64)

        for ibot_separate_head in [False, True]:
            with self.subTest(ibot_separate_head=ibot_separate_head):
                backbone = registry.net_factory("vit_s32", 0, size=size)
                backbone.set_dynamic_size()
                student = dino_v2.DINOv2Student(
                    backbone,
                    config={
                        "dino_out_dim": 128,
                        "use_bn": False,
                        "num_layers": 2,
                        "hidden_dim": 128,
                        "head_bottleneck_dim": 32,
                        "ibot_separate_head": ibot_separate_head,
                        "ibot_out_dim": 128,
                    },
                )

                global_crops = torch.rand(batch_size * 2, DEFAULT_NUM_CHANNELS, *size)
                local_crops = torch.rand(batch_size * 2, DEFAULT_NUM_CHANNELS, size[0] // 2, size[1] // 2)
                seq_len = (size[0] // backbone.max_stride) * (size[1] // backbone.max_stride)
                masks = torch.zeros(batch_size * 2, seq_len)
                masks[:, 0] = 1.0
                mask_indices_list = masks.flatten().nonzero().flatten()
                upper_bound = len(mask_indices_list) + 2

                student.eval()
                with torch.no_grad():
                    expected = student(global_crops, local_crops, masks, upper_bound, mask_indices_list)

                student.set_grad_checkpointing(segments=2)
                out = student(global_crops, local_crops, masks, upper_bound, mask_indices_list)

                # Verify forward with checkpointing
                self.assertEqual(set(out.keys()), set(expected.keys()))
                for key, actual_tensor in out.items():
                    expected_tensor = expected[key]
                    self.assertEqual(actual_tensor.size(), expected_tensor.size())
                    self.assertTrue(torch.allclose(actual_tensor, expected_tensor))
                    self.assertTrue(torch.isfinite(actual_tensor).all().item())

                # Check grads
                loss = sum(t.square().mean() for t in out.values())
                loss.backward()
                for name, param in student.named_parameters():
                    self.assertIsNotNone(param.grad, msg=f"missing grad for {name}")
                    self.assertTrue(torch.isfinite(param.grad).all().item(), msg=f"non-finite grad for {name}")

    def test_dino_v2_loss_forward_matches_reference(self) -> None:
        torch.manual_seed(0)
        batch_size = 3
        out_dim = 16
        n_students = 4
        n_teachers = 2

        dino_loss = dino_v2.DINOLoss(out_dim, student_temp=0.1, center_momentum=0.9)

        # Student outputs are logits (any real values)
        student_output_list = [torch.randn(batch_size, out_dim, requires_grad=True) for _ in range(n_students)]

        # Teacher outputs should be valid probability distributions (softmax outputs)
        teacher_out_softmax_centered_list = [
            F.softmax(torch.randn(batch_size, out_dim), dim=-1) for _ in range(n_teachers)
        ]

        # Test forward pass
        loss_reference = dino_loss.forward_reference(student_output_list, teacher_out_softmax_centered_list)
        loss_vectorized = dino_loss.forward(student_output_list, teacher_out_softmax_centered_list)

        self.assertEqual(loss_reference.ndim, 0)
        self.assertEqual(loss_vectorized.ndim, 0)
        self.assertTrue(torch.allclose(loss_reference, loss_vectorized, rtol=1e-5, atol=1e-5))

        # Test gradients match
        loss_reference.backward()
        grads_reference = [s.grad.clone() for s in student_output_list]

        for s in student_output_list:
            s.grad = None

        loss_vectorized = dino_loss.forward(student_output_list, teacher_out_softmax_centered_list)
        loss_vectorized.backward()

        for g_reference, s in zip(grads_reference, student_output_list):
            self.assertTrue(torch.allclose(g_reference, s.grad, rtol=1e-5, atol=1e-5))

    def test_dino_v2_queue(self) -> None:
        batch_size = 4
        size = (192, 192)
        backbone = registry.net_factory("vit_s16", 0, size=size)
        backbone.set_dynamic_size()

        # Without iBOT head
        teacher = dino_v2.DINOv2Teacher(
            backbone,
            config={
                "dino_out_dim": 4096,
                "use_bn": False,
                "num_layers": 3,
                "hidden_dim": 2048,
                "head_bottleneck_dim": 256,
                "ibot_separate_head": False,
            },
        )
        student = dino_v2.DINOv2Student(
            backbone,
            config={
                "dino_out_dim": 4096,
                "use_bn": False,
                "num_layers": 3,
                "hidden_dim": 2048,
                "head_bottleneck_dim": 256,
                "ibot_separate_head": False,
            },
        )

        x = torch.rand(batch_size * 2, DEFAULT_NUM_CHANNELS, *size)
        local_x = torch.rand(batch_size * 4, DEFAULT_NUM_CHANNELS, size[0] // 2, size[1] // 2)
        mask_generator = masking.BlockMasking(
            (size[0] // backbone.stem_stride, size[1] // backbone.stem_stride), 1, 3, 0.66, 1.5
        )
        masks = mask_generator(batch_size * 2)  # Not quite the same, but close enough
        mask_indices_list = masks.flatten().nonzero().flatten()
        upper_bound = len(mask_indices_list) + 16
        teacher_temp = torch.tensor(0.04)
        n_masked_patches = len(mask_indices_list)

        # Loss
        dino_loss = dino_v2.DINOLoss(4096, student_temp=0.1, center_momentum=0.9, queue_size=10)
        koleo_loss = dino_v2.KoLeoLoss()
        ibot_patch_loss = dino_v2.iBOTPatchLoss(4096, student_temp=0.1, center_momentum=0.9, queue_size=10)

        teacher_embedding_after_head_list = []
        for _ in range(3):
            with torch.no_grad():
                teacher_embedding_after_head, teacher_masked_patch_tokens_after_head = teacher(
                    x, 2, upper_bound=upper_bound, mask_indices_list=mask_indices_list
                )

            student_output = student(x, local_x, masks, upper_bound, mask_indices_list)
            student_global_embedding = student_output["global_embedding"]
            student_local_embedding_after_head = student_output["local_embedding_after_head"]
            student_global_masked_patch_tokens_after_head = student_output["global_masked_patch_tokens_after_head"]

            teacher_embedding_after_head_list.append(teacher_embedding_after_head)

            teacher_dino_softmax_centered = dino_loss.sinkhorn_knopp_teacher(
                teacher_embedding_after_head, teacher_temp=teacher_temp
            ).view(2, -1, *teacher_embedding_after_head.shape[1:])

            masked_teacher_ibot_softmax_centered = ibot_patch_loss.sinkhorn_knopp_teacher(
                teacher_masked_patch_tokens_after_head,
                teacher_temp=teacher_temp,
            )

            self.assertFalse(torch.isnan(teacher_dino_softmax_centered).any())
            self.assertEqual(teacher_dino_softmax_centered.size(), (2, batch_size, 4096))
            self.assertFalse(torch.isnan(masked_teacher_ibot_softmax_centered).any())
            self.assertEqual(masked_teacher_ibot_softmax_centered.size(), (len(mask_indices_list), 4096))

            loss_dino = dino_loss(student_local_embedding_after_head.chunk(4), teacher_dino_softmax_centered.unbind(0))
            loss_koleo = sum(koleo_loss(p) for p in student_global_embedding.chunk(2))
            masks_weight = (1 / masks.sum(-1).clamp(min=1.0)).unsqueeze(-1).expand_as(masks)[masks.bool()]
            loss_ibot_patch = ibot_patch_loss(
                student_global_masked_patch_tokens_after_head,
                masked_teacher_ibot_softmax_centered,
                student_masks_flat=masks,
                masks_weight=masks_weight,
                n_masked_patches=n_masked_patches,
            )

            # DINO loss
            self.assertFalse(torch.isnan(loss_dino).any())
            self.assertEqual(loss_dino.ndim, 0)

            # KoLeo loss
            self.assertFalse(torch.isnan(loss_koleo).any())
            self.assertEqual(loss_koleo.ndim, 0)

            # iBOT loss
            self.assertFalse(torch.isnan(loss_ibot_patch).any())
            self.assertEqual(loss_ibot_patch.ndim, 0)

        q = dino_loss.sinkhorn_queue
        assert q is not None

        # Queue state tracing:
        # - After iteration 1: positions 0-7 filled, queue_ptr = 8
        # - After iteration 2: write at 8-9, wrap to 0-5, queue_ptr = 6
        # - After iteration 3: write at 6-9, wrap to 0-3, queue_ptr = 4

        # Leftover from previous run
        self.assertTrue(
            torch.equal(
                q.queue[4:6],  # queue_ptr : queue_size - queue_ptr
                teacher_embedding_after_head_list[-2][-2:],
            )
        )

        # Start of this run
        self.assertTrue(
            torch.equal(
                q.queue[6:10],  # queue_size - queue_ptr : queue_size
                teacher_embedding_after_head_list[-1][:4],
            )
        )

        # Rollover of this run
        self.assertTrue(
            torch.equal(
                q.queue[:4],  # 0 : queue_ptr
                teacher_embedding_after_head_list[-1][4:],
            )
        )

    def test_dino_v2_sk_no_mutation(self) -> None:
        dino_loss = dino_v2.DINOLoss(256, student_temp=0.1, center_momentum=0.9, queue_size=2)
        ibot_patch_loss = dino_v2.iBOTPatchLoss(256, student_temp=0.1, center_momentum=0.9, queue_size=2)
        teacher_temp = torch.tensor(0.04)

        # Run a few steps to fill the queue
        for _ in range(3):
            teacher_output = torch.randn(8, 256)
            teacher_output_clone = teacher_output.clone()
            dino_loss.sinkhorn_knopp_teacher(teacher_output, teacher_temp=teacher_temp)
            self.assertTrue(torch.equal(teacher_output, teacher_output_clone))

            patch_output = torch.randn(16, 256)
            patch_output_clone = patch_output.clone()
            ibot_patch_loss.sinkhorn_knopp_teacher(patch_output, teacher_temp=teacher_temp)
            self.assertTrue(torch.equal(patch_output, patch_output_clone))

        dino_loss = dino_v2.DINOLoss(256, student_temp=0.1, center_momentum=0.9, queue_size=None)
        ibot_patch_loss = dino_v2.iBOTPatchLoss(256, student_temp=0.1, center_momentum=0.9, queue_size=None)

        for _ in range(3):
            teacher_output = torch.randn(8, 256)
            teacher_output_clone = teacher_output.clone()
            dino_loss.sinkhorn_knopp_teacher(teacher_output, teacher_temp=teacher_temp)
            self.assertTrue(torch.equal(teacher_output, teacher_output_clone))

            patch_output = torch.randn(16, 256)
            patch_output_clone = patch_output.clone()
            ibot_patch_loss.sinkhorn_knopp_teacher(patch_output, teacher_temp=teacher_temp)
            self.assertTrue(torch.equal(patch_output, patch_output_clone))

    def test_dino_v2_queue_resize(self) -> None:
        def make_losses(dino_queue_size: int, ibot_queue_size: int) -> torch.nn.ModuleDict:
            return torch.nn.ModuleDict(
                {
                    "dino_loss": dino_v2.DINOLoss(8, student_temp=0.1, center_momentum=0.9, queue_size=dino_queue_size),
                    "ibot_patch_loss": dino_v2.iBOTPatchLoss(
                        8, student_temp=0.1, center_momentum=0.9, queue_size=ibot_queue_size
                    ),
                }
            )

        # DINO queue is full and wrapped (queue_ptr = 2), iBOT queue is partially filled (queue_ptr = 3)
        entries = torch.randn(8, 8)
        losses = make_losses(6, 6)
        losses["dino_loss"].sinkhorn_queue(entries[:4])
        losses["dino_loss"].sinkhorn_queue(entries[4:])
        losses["ibot_patch_loss"].sinkhorn_queue(entries[:3])
        state_dict = losses.state_dict()

        # Same size, loaded as is
        resized = make_losses(6, 6)
        resized.load_state_dict(state_dict)
        self.assertTrue(
            torch.equal(resized["dino_loss"].sinkhorn_queue.queue, losses["dino_loss"].sinkhorn_queue.queue)
        )
        self.assertEqual(resized["dino_loss"].sinkhorn_queue.get_extra_state()["queue_ptr"], 2)

        # Shrink, the most recent entries are kept
        resized = make_losses(4, 2)
        resized.load_state_dict(state_dict)
        dino_queue = resized["dino_loss"].sinkhorn_queue
        ibot_queue = resized["ibot_patch_loss"].sinkhorn_queue
        self.assertTrue(torch.equal(dino_queue.get(), entries[4:]))
        self.assertEqual(dino_queue.get_extra_state(), {"version": 1, "queue_ptr": 0, "queue_full": True})
        self.assertTrue(torch.equal(ibot_queue.get(), entries[1:3]))
        self.assertEqual(ibot_queue.get_extra_state(), {"version": 1, "queue_ptr": 0, "queue_full": True})

        # Grow, existing entries are kept in chronological order
        resized = make_losses(10, 5)
        resized.load_state_dict(state_dict)
        dino_queue = resized["dino_loss"].sinkhorn_queue
        ibot_queue = resized["ibot_patch_loss"].sinkhorn_queue
        self.assertIsNone(dino_queue.get())
        self.assertTrue(torch.equal(dino_queue.queue[:6], entries[2:]))
        self.assertEqual(dino_queue.get_extra_state(), {"version": 1, "queue_ptr": 6, "queue_full": False})
        self.assertIsNone(ibot_queue.get())
        self.assertTrue(torch.equal(ibot_queue.queue[:3], entries[:3]))
        self.assertEqual(ibot_queue.get_extra_state(), {"version": 1, "queue_ptr": 3, "queue_full": False})

        # Training continues from the resized state
        new_entries = torch.randn(4, 8)
        dino_queue(new_entries)
        self.assertTrue(torch.equal(dino_queue.get(), torch.concat([entries[2:], new_entries])))

        # Queue dimension mismatch is not resized
        with self.assertRaises(RuntimeError):
            dino_v2.DINOLoss(16, student_temp=0.1, center_momentum=0.9, queue_size=4).load_state_dict(
                losses["dino_loss"].state_dict()
            )

    def test_franca(self) -> None:
        batch_size = 4
        size = (192, 192)
        dino_out_dim = 4096
        num_nesting_levels = 3
        backbone = registry.net_factory("vit_s16", 0, size=size)
        backbone.set_dynamic_size()

        # Without iBOT head
        backbone_state = copy.deepcopy(backbone.state_dict())
        teacher = franca.FrancaTeacher(
            backbone,
            config={
                "dino_out_dim": dino_out_dim,
                "use_bn": False,
                "num_layers": 3,
                "hidden_dim": 2048,
                "head_bottleneck_dim": 256,
                "ibot_separate_head": False,
                "nesting_levels": num_nesting_levels,
            },
        )

        # SSL construction must not replace the backbone or modify its state
        self.assertIs(teacher.backbone, backbone)
        ssl_backbone_state = teacher.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: (
                    f"Franca teacher modified backbone state '{name}' during construction:\n{msg}"
                ),
            )

        del backbone_state

        backbone_state = copy.deepcopy(backbone.state_dict())
        student = franca.FrancaStudent(
            backbone,
            config={
                "dino_out_dim": dino_out_dim,
                "use_bn": False,
                "num_layers": 3,
                "hidden_dim": 2048,
                "head_bottleneck_dim": 256,
                "ibot_separate_head": False,
                "nesting_levels": num_nesting_levels,
            },
        )

        # SSL construction must not replace the backbone or modify its state
        self.assertIs(student.backbone, backbone)
        ssl_backbone_state = student.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: (
                    f"Franca student modified backbone state '{name}' during construction:\n{msg}"
                ),
            )

        del backbone_state

        x = torch.rand(batch_size * 2, DEFAULT_NUM_CHANNELS, *size)
        local_x = torch.rand(batch_size * 4, DEFAULT_NUM_CHANNELS, size[0] // 2, size[1] // 2)
        mask_generator = masking.BlockMasking(
            (size[0] // backbone.stem_stride, size[1] // backbone.stem_stride), 1, 3, 0.66, 1.5
        )
        masks = mask_generator(batch_size * 2)  # Not quite the same, but close enough
        mask_indices_list = masks.flatten().nonzero().flatten()
        upper_bound = len(mask_indices_list) + 16

        with torch.no_grad():
            teacher_embedding_after_head, teacher_masked_patch_tokens_after_head = teacher(
                x, 2, upper_bound=upper_bound, mask_indices_list=mask_indices_list
            )

        student_output = student(x, local_x, masks, upper_bound, mask_indices_list)
        student_global_embedding = student_output["global_embedding"]
        student_global_embedding_after_head = student_output["global_embedding_after_head"]
        student_local_embedding_after_head = student_output["local_embedding_after_head"]
        student_global_masked_patch_tokens_after_head = student_output["global_masked_patch_tokens_after_head"]

        # Teacher outputs are tuples (one per nesting level)
        self.assertEqual(len(teacher_embedding_after_head), num_nesting_levels)
        self.assertEqual(len(teacher_masked_patch_tokens_after_head), num_nesting_levels)
        for i, t in enumerate(teacher_embedding_after_head):
            expected_dim = dino_out_dim // (2 ** (num_nesting_levels - 1 - i))
            self.assertFalse(torch.isnan(t).any())
            self.assertEqual(t.size(), (batch_size * 2, expected_dim))

        for i, t in enumerate(teacher_masked_patch_tokens_after_head):
            expected_dim = dino_out_dim // (2 ** (num_nesting_levels - 1 - i))
            self.assertFalse(torch.isnan(t).any())
            self.assertEqual(t.size(), (len(mask_indices_list), expected_dim))

        # Student outputs
        self.assertFalse(torch.isnan(student_global_embedding).any())
        self.assertEqual(student_global_embedding.size(), (batch_size * 2, backbone.embedding_size))

        self.assertEqual(len(student_global_embedding_after_head), num_nesting_levels)
        self.assertEqual(len(student_local_embedding_after_head), num_nesting_levels)
        self.assertEqual(len(student_global_masked_patch_tokens_after_head), num_nesting_levels)

        for i, t in enumerate(student_global_embedding_after_head):
            expected_dim = dino_out_dim // (2 ** (num_nesting_levels - 1 - i))
            self.assertFalse(torch.isnan(t).any())
            self.assertEqual(t.size(), (batch_size * 2, expected_dim))

        for i, t in enumerate(student_local_embedding_after_head):
            expected_dim = dino_out_dim // (2 ** (num_nesting_levels - 1 - i))
            self.assertFalse(torch.isnan(t).any())
            self.assertEqual(t.size(), (batch_size * 4, expected_dim))

        for i, t in enumerate(student_global_masked_patch_tokens_after_head):
            expected_dim = dino_out_dim // (2 ** (num_nesting_levels - 1 - i))
            self.assertFalse(torch.isnan(t).any())
            self.assertEqual(t.size(), (len(mask_indices_list), expected_dim))

        # With iBOT head
        teacher = franca.FrancaTeacher(
            backbone,
            config={
                "dino_out_dim": dino_out_dim,
                "use_bn": False,
                "num_layers": 3,
                "hidden_dim": 2048,
                "head_bottleneck_dim": 256,
                "ibot_separate_head": True,
                "ibot_out_dim": dino_out_dim,
                "nesting_levels": num_nesting_levels,
            },
        )
        student = franca.FrancaStudent(
            backbone,
            config={
                "dino_out_dim": dino_out_dim,
                "use_bn": False,
                "num_layers": 3,
                "hidden_dim": 2048,
                "head_bottleneck_dim": 256,
                "ibot_separate_head": True,
                "ibot_out_dim": dino_out_dim,
                "nesting_levels": num_nesting_levels,
            },
        )

        masks = mask_generator(batch_size * 2)
        masks = masks.to(torch.long)
        mask_indices_list = masks.flatten().nonzero().flatten()
        upper_bound = len(mask_indices_list) + 16

        with torch.no_grad():
            teacher_embedding_after_head, teacher_masked_patch_tokens_after_head = teacher(
                x, 2, upper_bound=upper_bound, mask_indices_list=mask_indices_list
            )

        student_output = student(x, local_x, masks, upper_bound, mask_indices_list)
        student_global_embedding = student_output["global_embedding"]
        student_global_embedding_after_head = student_output["global_embedding_after_head"]
        student_local_embedding_after_head = student_output["local_embedding_after_head"]
        student_global_masked_patch_tokens_after_head = student_output["global_masked_patch_tokens_after_head"]

        # Verify shapes again with separate iBOT head
        self.assertEqual(len(teacher_embedding_after_head), num_nesting_levels)
        self.assertEqual(len(teacher_masked_patch_tokens_after_head), num_nesting_levels)

        # Loss - Sinkhorn-Knopp only (centering not supported for MRL)
        dino_loss = franca.DINOLossMRL(student_temp=0.1, nesting_levels=num_nesting_levels)
        koleo_loss = dino_v2.KoLeoLoss()
        ibot_patch_loss = franca.iBOTPatchLossMRL(student_temp=0.1, nesting_levels=num_nesting_levels)

        teacher_temp = torch.tensor(0.04)
        n_masked_patches = len(mask_indices_list)

        # Sinkhorn-Knopp centering
        teacher_dino_softmax_centered_list = dino_loss.teacher_sinkhorn(
            teacher_embedding_after_head, teacher_temp=teacher_temp
        )

        masked_teacher_ibot_softmax_centered = ibot_patch_loss.teacher_sinkhorn(
            teacher_masked_patch_tokens_after_head,
            teacher_temp=teacher_temp,
        )

        self.assertEqual(len(teacher_dino_softmax_centered_list), num_nesting_levels)
        self.assertEqual(len(masked_teacher_ibot_softmax_centered), num_nesting_levels)
        for t in teacher_dino_softmax_centered_list:
            self.assertFalse(torch.isnan(t).any())
        for t in masked_teacher_ibot_softmax_centered:
            self.assertFalse(torch.isnan(t).any())

        # DINO loss
        n_local_crops = 4
        n_global_crops = 2
        loss_dino = dino_loss(
            list(student_local_embedding_after_head),
            teacher_dino_softmax_centered_list,
            n_crops=(n_local_crops, n_global_crops),
            teacher_global=False,
        )
        self.assertFalse(torch.isnan(loss_dino).any())
        self.assertEqual(loss_dino.ndim, 0)

        # KoLeo loss
        loss_koleo = sum(koleo_loss(p) for p in student_global_embedding.chunk(2))
        self.assertFalse(torch.isnan(loss_koleo).any())
        self.assertEqual(loss_koleo.ndim, 0)

        # iBOT loss
        masks_weight = (1 / masks.sum(-1).clamp(min=1.0)).unsqueeze(-1).expand_as(masks)[masks.bool()]
        loss_ibot_patch = ibot_patch_loss(
            student_global_masked_patch_tokens_after_head,
            masked_teacher_ibot_softmax_centered,
            student_masks_flat=masks,
            masks_weight=masks_weight,
            n_masked_patches=n_masked_patches,
        )
        self.assertFalse(torch.isnan(loss_ibot_patch).any())
        self.assertEqual(loss_ibot_patch.ndim, 0)

    def test_franca_moe_training_output(self) -> None:
        batch_size = 4
        size = (64, 64)
        dino_out_dim = 128
        num_nesting_levels = 2
        backbone = registry.net_factory("vit_moe_t16_4e1s1p_2k_last1o1", 0, size=size)
        student = franca.FrancaStudent(
            backbone,
            config={
                "dino_out_dim": dino_out_dim,
                "use_bn": False,
                "num_layers": 2,
                "hidden_dim": 128,
                "head_bottleneck_dim": 32,
                "ibot_separate_head": False,
                "nesting_levels": num_nesting_levels,
            },
        )
        student.train()

        global_crops = torch.rand(batch_size * 2, DEFAULT_NUM_CHANNELS, *size)
        local_crops = torch.rand(batch_size * 2, DEFAULT_NUM_CHANNELS, *size)
        seq_len = (size[0] // backbone.max_stride) * (size[1] // backbone.max_stride)
        masks = torch.zeros(batch_size * 2, seq_len)
        masks[:, :2] = 1.0
        mask_indices_list = masks.flatten().nonzero().flatten()
        upper_bound = len(mask_indices_list) + 4

        outputs = student(global_crops, local_crops, masks, upper_bound, mask_indices_list)
        self.assertEqual(
            set(outputs.keys()),
            {
                "global_embedding",
                "global_embedding_after_head",
                "local_embedding_after_head",
                "global_masked_patch_tokens_after_head",
            },
        )

        outputs_with_aux = student(
            global_crops,
            local_crops,
            masks,
            upper_bound,
            mask_indices_list,
            return_moe_training_output=True,
        )
        self.assertIn("moe_training_output", outputs_with_aux)

        student_global_embedding = outputs_with_aux["global_embedding"]
        student_global_embedding_after_head = outputs_with_aux["global_embedding_after_head"]
        student_local_embedding_after_head = outputs_with_aux["local_embedding_after_head"]
        student_global_masked_patch_tokens_after_head = outputs_with_aux["global_masked_patch_tokens_after_head"]
        moe_training_output = outputs_with_aux["moe_training_output"]

        self.assertFalse(torch.isnan(student_global_embedding).any())
        self.assertEqual(student_global_embedding.size(), (batch_size * 2, backbone.embedding_size))
        self.assertEqual(len(student_global_embedding_after_head), num_nesting_levels)
        self.assertEqual(len(student_local_embedding_after_head), num_nesting_levels)
        self.assertEqual(len(student_global_masked_patch_tokens_after_head), num_nesting_levels)
        self.assertEqual(student_global_embedding_after_head[-1].size(), (batch_size * 2, dino_out_dim))
        self.assertEqual(student_local_embedding_after_head[-1].size(), (batch_size * 2, dino_out_dim))
        self.assertEqual(
            student_global_masked_patch_tokens_after_head[-1].size(), (len(mask_indices_list), dino_out_dim)
        )
        self.assertFalse(torch.isnan(moe_training_output["auxiliary_loss"]).any())
        self.assertEqual(moe_training_output["auxiliary_loss"].ndim, 0)
        self.assertEqual(moe_training_output["expert_loads"].size(), (1, 4))
        self.assertEqual(moe_training_output["expert_loads"].sum(), batch_size * 8 * seq_len)

    def test_franca_loss_forward_matches_reference(self) -> None:
        torch.manual_seed(0)
        batch_size = 3
        out_dim = 16
        n_local_crops = 4
        n_global_crops = 2
        num_nesting_levels = 3

        dino_loss = franca.DINOLossMRL(student_temp=0.1, nesting_levels=num_nesting_levels)

        # Student outputs are logits (any real values) - one tensor per nesting level
        student_output_list = [
            torch.randn(batch_size * n_local_crops, out_dim // (2 ** (num_nesting_levels - 1 - i)), requires_grad=True)
            for i in range(num_nesting_levels)
        ]

        # Teacher outputs should be valid probability distributions - one tensor per nesting level
        teacher_out_softmax_centered_list = [
            F.softmax(torch.randn(n_global_crops * batch_size, out_dim // (2 ** (num_nesting_levels - 1 - i))), dim=-1)
            for i in range(num_nesting_levels)
        ]

        # Test forward pass (teacher_global=False)
        loss_reference = dino_loss.forward_reference(
            student_output_list,
            teacher_out_softmax_centered_list,
            n_crops=(n_local_crops, n_global_crops),
            teacher_global=False,
        )
        loss_vectorized = dino_loss.forward(
            student_output_list,
            teacher_out_softmax_centered_list,
            n_crops=(n_local_crops, n_global_crops),
            teacher_global=False,
        )

        self.assertEqual(loss_reference.ndim, 0)
        self.assertEqual(loss_vectorized.ndim, 0)
        self.assertTrue(torch.allclose(loss_reference, loss_vectorized, rtol=1e-5, atol=1e-5))

        # Test gradients match (teacher_global=False)
        loss_reference.backward()
        grads_reference = [s.grad.clone() for s in student_output_list]

        for s in student_output_list:
            s.grad = None

        loss_vectorized = dino_loss.forward(
            student_output_list,
            teacher_out_softmax_centered_list,
            n_crops=(n_local_crops, n_global_crops),
            teacher_global=False,
        )
        loss_vectorized.backward()

        for g_reference, s in zip(grads_reference, student_output_list):
            self.assertTrue(torch.allclose(g_reference, s.grad, rtol=1e-5, atol=1e-5))

        # Test forward pass (teacher_global=True)
        for s in student_output_list:
            s.grad = None

        student_global_list = [
            torch.randn(batch_size * n_global_crops, out_dim // (2 ** (num_nesting_levels - 1 - i)), requires_grad=True)
            for i in range(num_nesting_levels)
        ]

        loss_reference_global = dino_loss.forward_reference(
            student_global_list, teacher_out_softmax_centered_list, n_crops=n_global_crops, teacher_global=True
        )
        loss_vectorized_global = dino_loss.forward(
            student_global_list, teacher_out_softmax_centered_list, n_crops=n_global_crops, teacher_global=True
        )

        self.assertEqual(loss_reference_global.ndim, 0)
        self.assertEqual(loss_vectorized_global.ndim, 0)
        self.assertTrue(torch.allclose(loss_reference_global, loss_vectorized_global, rtol=1e-5, atol=1e-5))

        # Test gradients match (teacher_global=True)
        loss_reference_global.backward()
        grads_reference_global = [s.grad.clone() for s in student_global_list]

        for s in student_global_list:
            s.grad = None

        loss_vectorized_global = dino_loss.forward(
            student_global_list, teacher_out_softmax_centered_list, n_crops=n_global_crops, teacher_global=True
        )
        loss_vectorized_global.backward()

        for g_reference, s in zip(grads_reference_global, student_global_list):
            self.assertTrue(torch.allclose(g_reference, s.grad, rtol=1e-5, atol=1e-5))

    def test_franca_queue(self) -> None:
        batch_size = 4
        size = (192, 192)
        dino_out_dim = 4096
        num_nesting_levels = 3
        backbone = registry.net_factory("vit_s16", 0, size=size)
        backbone.set_dynamic_size()

        # Without iBOT head
        teacher = franca.FrancaTeacher(
            backbone,
            config={
                "dino_out_dim": dino_out_dim,
                "use_bn": False,
                "num_layers": 3,
                "hidden_dim": 2048,
                "head_bottleneck_dim": 256,
                "ibot_separate_head": False,
                "nesting_levels": num_nesting_levels,
            },
        )
        student = franca.FrancaStudent(
            backbone,
            config={
                "dino_out_dim": dino_out_dim,
                "use_bn": False,
                "num_layers": 3,
                "hidden_dim": 2048,
                "head_bottleneck_dim": 256,
                "ibot_separate_head": False,
                "nesting_levels": num_nesting_levels,
            },
        )

        x = torch.rand(batch_size * 2, DEFAULT_NUM_CHANNELS, *size)
        local_x = torch.rand(batch_size * 4, DEFAULT_NUM_CHANNELS, size[0] // 2, size[1] // 2)
        mask_generator = masking.BlockMasking(
            (size[0] // backbone.stem_stride, size[1] // backbone.stem_stride), 1, 3, 0.66, 1.5
        )
        masks = mask_generator(batch_size * 2)  # Not quite the same, but close enough
        mask_indices_list = masks.flatten().nonzero().flatten()
        upper_bound = len(mask_indices_list) + 16
        teacher_temp = torch.tensor(0.04)
        n_masked_patches = len(mask_indices_list)
        n_local_crops = 4
        n_global_crops = 2

        # Loss
        dino_loss = franca.DINOLossMRL(
            student_temp=0.1,
            nesting_levels=num_nesting_levels,
            queue_size=10,
            out_dim=dino_out_dim,
        )
        koleo_loss = dino_v2.KoLeoLoss()
        ibot_patch_loss = franca.iBOTPatchLossMRL(
            student_temp=0.1,
            nesting_levels=num_nesting_levels,
            queue_size=10,
            out_dim=dino_out_dim,
        )

        teacher_embedding_after_head_list = []
        for _ in range(3):
            with torch.no_grad():
                teacher_embedding_after_head, teacher_masked_patch_tokens_after_head = teacher(
                    x, 2, upper_bound=upper_bound, mask_indices_list=mask_indices_list
                )

            student_output = student(x, local_x, masks, upper_bound, mask_indices_list)
            student_global_embedding = student_output["global_embedding"]
            student_local_embedding_after_head = student_output["local_embedding_after_head"]
            student_global_masked_patch_tokens_after_head = student_output["global_masked_patch_tokens_after_head"]

            teacher_embedding_after_head_list.append(teacher_embedding_after_head)

            teacher_dino_softmax_centered_list = dino_loss.teacher_sinkhorn(
                teacher_embedding_after_head, teacher_temp=teacher_temp
            )

            masked_teacher_ibot_softmax_centered = ibot_patch_loss.teacher_sinkhorn(
                teacher_masked_patch_tokens_after_head, teacher_temp=teacher_temp
            )

            self.assertEqual(len(teacher_dino_softmax_centered_list), num_nesting_levels)
            self.assertEqual(len(masked_teacher_ibot_softmax_centered), num_nesting_levels)
            for t in teacher_dino_softmax_centered_list:
                self.assertFalse(torch.isnan(t).any())
            for t in masked_teacher_ibot_softmax_centered:
                self.assertFalse(torch.isnan(t).any())

            loss_dino = dino_loss(
                list(student_local_embedding_after_head),
                teacher_dino_softmax_centered_list,
                n_crops=(n_local_crops, n_global_crops),
                teacher_global=False,
            )
            loss_koleo = sum(koleo_loss(p) for p in student_global_embedding.chunk(2))
            masks_weight = (1 / masks.sum(-1).clamp(min=1.0)).unsqueeze(-1).expand_as(masks)[masks.bool()]
            loss_ibot_patch = ibot_patch_loss(
                student_global_masked_patch_tokens_after_head,
                masked_teacher_ibot_softmax_centered,
                student_masks_flat=masks,
                masks_weight=masks_weight,
                n_masked_patches=n_masked_patches,
            )

            # DINO loss
            self.assertFalse(torch.isnan(loss_dino).any())
            self.assertEqual(loss_dino.ndim, 0)

            # KoLeo loss
            self.assertFalse(torch.isnan(loss_koleo).any())
            self.assertEqual(loss_koleo.ndim, 0)

            # iBOT loss
            self.assertFalse(torch.isnan(loss_ibot_patch).any())
            self.assertEqual(loss_ibot_patch.ndim, 0)

        queue = dino_loss.teacher_sinkhorn.sinkhorn_queue
        assert queue is not None
        packed_teacher_embeddings = [torch.concat(outputs, dim=1) for outputs in teacher_embedding_after_head_list]

        # Queue state tracing:
        # - After iteration 1: positions 0-7 filled, queue_ptr = 8
        # - After iteration 2: write at 8-9, wrap to 0-5, queue_ptr = 6
        # - After iteration 3: write at 6-9, wrap to 0-3, queue_ptr = 4

        # Leftover from previous run
        self.assertTrue(
            torch.equal(
                queue.queue[4:6],  # queue_ptr : queue_size - queue_ptr
                packed_teacher_embeddings[-2][-2:],
            )
        )

        # Start of this run
        self.assertTrue(
            torch.equal(
                queue.queue[6:10],  # queue_size - queue_ptr : queue_size
                packed_teacher_embeddings[-1][:4],
            )
        )

        # Rollover of this run
        self.assertTrue(
            torch.equal(
                queue.queue[:4],  # 0 : queue_ptr
                packed_teacher_embeddings[-1][4:],
            )
        )

    @unittest.skipUnless(env_bool("SLOW_TESTS"), "Avoid slow tests")
    def test_franca_grad_checkpointing(self) -> None:
        batch_size = 1
        size = (64, 64)

        def flatten_outputs(values: dict[str, torch.Tensor | tuple[torch.Tensor, ...]]) -> list[torch.Tensor]:
            tensors = []
            for value in values.values():
                if isinstance(value, torch.Tensor):
                    tensors.append(value)
                else:
                    tensors.extend(value)

            return tensors

        backbone = registry.net_factory("vit_s32", 0, size=size)
        backbone.set_dynamic_size()
        student = franca.FrancaStudent(
            backbone,
            config={
                "dino_out_dim": 128,
                "use_bn": False,
                "num_layers": 2,
                "hidden_dim": 128,
                "head_bottleneck_dim": 32,
                "ibot_separate_head": True,
                "ibot_out_dim": 128,
                "nesting_levels": 2,
            },
        )

        global_crops = torch.rand(batch_size * 2, DEFAULT_NUM_CHANNELS, *size)
        local_crops = torch.rand(batch_size * 2, DEFAULT_NUM_CHANNELS, size[0] // 2, size[1] // 2)
        seq_len = (size[0] // backbone.max_stride) * (size[1] // backbone.max_stride)
        masks = torch.zeros(batch_size * 2, seq_len)
        masks[:, 0] = 1.0
        mask_indices_list = masks.flatten().nonzero().flatten()
        upper_bound = len(mask_indices_list) + 2

        student.eval()
        with torch.no_grad():
            expected = student(global_crops, local_crops, masks, upper_bound, mask_indices_list)

        student.set_grad_checkpointing(segments=2)
        out = student(global_crops, local_crops, masks, upper_bound, mask_indices_list)

        flat_expected = flatten_outputs(expected)
        flat_out = flatten_outputs(out)
        self.assertEqual(len(flat_out), len(flat_expected))
        for actual_tensor, expected_tensor in zip(flat_out, flat_expected):
            self.assertEqual(actual_tensor.size(), expected_tensor.size())
            self.assertTrue(torch.allclose(actual_tensor, expected_tensor))
            self.assertTrue(torch.isfinite(actual_tensor).all().item())

        loss = sum(t.square().mean() for t in flat_out)
        loss.backward()
        grads = [param.grad for param in student.parameters() if param.grad is not None]
        self.assertGreater(len(grads), 0)
        for grad in grads:
            self.assertTrue(torch.isfinite(grad).all().item())

    def test_franca_sk_no_mutation(self) -> None:
        num_nesting_levels = 2
        out_dim = 256
        teacher_temp = torch.tensor(0.04)
        dino_loss = franca.DINOLossMRL(
            student_temp=0.1,
            nesting_levels=num_nesting_levels,
            queue_size=10,
            out_dim=out_dim,
        )
        ibot_patch_loss = franca.iBOTPatchLossMRL(
            student_temp=0.1,
            nesting_levels=num_nesting_levels,
            queue_size=10,
            out_dim=out_dim,
        )

        # Run a few steps to fill the queue
        for _ in range(3):
            teacher_output = (torch.randn(8, 128), torch.randn(8, 256))
            teacher_output_clone = (teacher_output[0].clone(), teacher_output[1].clone())
            dino_loss.teacher_sinkhorn(teacher_output, teacher_temp=teacher_temp)
            self.assertTrue(torch.equal(teacher_output[0], teacher_output_clone[0]))
            self.assertTrue(torch.equal(teacher_output[1], teacher_output_clone[1]))

            patch_output = (torch.randn(16, 128), torch.randn(16, 256))
            patch_output_clone = (patch_output[0].clone(), patch_output[1].clone())
            ibot_patch_loss.teacher_sinkhorn(patch_output, teacher_temp=teacher_temp)
            self.assertTrue(torch.equal(patch_output[0], patch_output_clone[0]))
            self.assertTrue(torch.equal(patch_output[1], patch_output_clone[1]))

        dino_loss = franca.DINOLossMRL(student_temp=0.1, nesting_levels=num_nesting_levels, queue_size=None)
        ibot_patch_loss = franca.iBOTPatchLossMRL(student_temp=0.1, nesting_levels=num_nesting_levels, queue_size=None)

        for _ in range(3):
            teacher_output = (torch.randn(8, 128), torch.randn(8, 256))
            teacher_output_clone = (teacher_output[0].clone(), teacher_output[1].clone())
            dino_loss.teacher_sinkhorn(teacher_output, teacher_temp=teacher_temp)
            self.assertTrue(torch.equal(teacher_output[0], teacher_output_clone[0]))
            self.assertTrue(torch.equal(teacher_output[1], teacher_output_clone[1]))

            patch_output = (torch.randn(16, 128), torch.randn(16, 256))
            patch_output_clone = (patch_output[0].clone(), patch_output[1].clone())
            ibot_patch_loss.teacher_sinkhorn(patch_output, teacher_temp=teacher_temp)
            self.assertTrue(torch.equal(patch_output[0], patch_output_clone[0]))
            self.assertTrue(torch.equal(patch_output[1], patch_output_clone[1]))

    def test_franca_queue_resize(self) -> None:
        def make_queue(queue_size: int) -> franca.SinkhornQueue:
            dino_loss = franca.DINOLossMRL(student_temp=0.1, nesting_levels=2, queue_size=queue_size, out_dim=8)
            queue = dino_loss.teacher_sinkhorn.sinkhorn_queue
            assert queue is not None
            return queue

        # Full and wrapped queue (queue_ptr = 2), nesting levels are packed as 4 + 8 dims
        entries = (torch.randn(8, 4), torch.randn(8, 8))
        queue = make_queue(6)
        queue(tuple(e[:4] for e in entries))
        queue(tuple(e[4:] for e in entries))
        state_dict = queue.state_dict()

        # Shrink, each nesting level keeps the most recent entries
        resized = make_queue(4)
        resized.load_state_dict(state_dict)
        queue_outputs = resized.get()
        assert queue_outputs is not None
        for level_queue, level_entries in zip(queue_outputs, entries):
            self.assertTrue(torch.equal(level_queue, level_entries[4:]))

        self.assertEqual(resized.get_extra_state(), {"version": 1, "queue_ptr": 0, "queue_full": True})

        # Grow, the queue fills up with new entries after the existing ones
        resized = make_queue(9)
        resized.load_state_dict(state_dict)
        self.assertIsNone(resized.get())
        self.assertEqual(resized.get_extra_state(), {"version": 1, "queue_ptr": 6, "queue_full": False})

        new_entries = (torch.randn(3, 4), torch.randn(3, 8))
        resized(new_entries)
        queue_outputs = resized.get()
        assert queue_outputs is not None
        for level_queue, level_entries, level_new_entries in zip(queue_outputs, entries, new_entries):
            self.assertTrue(torch.equal(level_queue, torch.concat([level_entries[2:], level_new_entries])))

    def test_i_jepa(self) -> None:
        batch_size = 4
        size = (192, 192)
        backbone = registry.net_factory("vit_s16", 0, size=size)
        backbone_state = copy.deepcopy(backbone.state_dict())
        net = i_jepa.I_JEPA(backbone, size=size)

        # SSL construction must not replace the backbone or modify its state
        self.assertIs(net.backbone, backbone)
        ssl_backbone_state = net.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: f"I-JEPA modified backbone state '{name}' during construction:\n{msg}",
            )

        del backbone_state

        input_size = (size[0] // backbone.stem_stride, size[1] // backbone.stem_stride)
        predictor = i_jepa.VisionTransformerPredictor(
            input_size,
            backbone.feature_dim,
            128,
            512,
            8,
            2,
            0.0,
        )
        mask_generator = i_jepa.MultiBlockMasking(
            input_size,
            enc_mask_scale=(0.85, 1.0),
            pred_mask_scale=(0.15, 0.25),
            aspect_ratio=(0.75, 1.5),
            n_enc=2,
            n_pred=3,
            min_keep=10,
            allow_overlap=False,
        )
        masks = mask_generator(batch_size)
        enc_masks = masks[0]
        pred_masks = masks[1]

        x = torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *size)

        #
        # Simulate a full step
        #

        # Target encoder
        h = backbone.masked_encoding_omission(x)["tokens"]
        h = backbone.flatten_features(h, include_special_tokens=False)
        h = i_jepa.apply_masks(h, pred_masks)
        h = i_jepa.repeat_interleave_batch(h, batch_size, repeat=len(enc_masks))

        # Context
        z = torch.concat([backbone.masked_encoding_omission(x, enc_mask)["tokens"] for enc_mask in enc_masks], dim=0)
        z = backbone.flatten_features(z, include_special_tokens=False)
        z = predictor(z, enc_masks, pred_masks)

        loss = F.smooth_l1_loss(z, h)

        self.assertEqual(h.size(0), batch_size * len(enc_masks) * len(pred_masks))
        self.assertEqual(z.size(0), batch_size * len(enc_masks) * len(pred_masks))

        self.assertEqual(h.size(2), backbone.feature_dim)
        self.assertEqual(z.size(2), backbone.feature_dim)

        self.assertEqual(h.size(1), z.size(1))

        self.assertEqual(loss.ndim, 0)

    def test_ibot(self) -> None:
        batch_size = 4
        backbone = registry.net_factory("vit_b32", 0)
        backbone.set_dynamic_size()
        backbone_state = copy.deepcopy(backbone.state_dict())
        net = ibot.iBOT(
            backbone,
            config={
                "out_dim": 128,
                "norm_last_layer": True,
                "num_layers": 3,
                "hidden_dim": 512,
                "bottleneck_dim": 256,
                "patch_out_dim": 192,
                "shared_head": False,
            },
        )

        # SSL construction must not replace the backbone or modify its state
        self.assertIs(net.backbone, backbone)
        ssl_backbone_state = net.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: f"iBOT modified backbone state '{name}' during construction:\n{msg}",
            )

        del backbone_state

        # Test network
        images = [
            # Global
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 128, 128)),
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 128, 128)),
            # Local
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 96, 96)),
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 96, 96)),
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 96, 96)),
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 96, 96)),
        ]

        mask_generator = masking.BlockMasking(
            (128 // backbone.stem_stride, 128 // backbone.stem_stride), 1, 3, 0.66, 1.5
        )
        masks = mask_generator(batch_size * 2)

        embedding_g, features_g = net(torch.concat(images[:2], dim=0), masks=masks)
        self.assertFalse(torch.isnan(embedding_g).any())
        self.assertFalse(torch.isnan(features_g).any())
        self.assertEqual(features_g.size(), (batch_size * 2, (128 // 32) ** 2, 192))
        self.assertEqual(embedding_g.size(), (batch_size * 2, 128))

        embedding_l, features_l = net(torch.concat(images[2:], dim=0), masks=None)
        self.assertFalse(torch.isnan(embedding_l).any())
        self.assertFalse(torch.isnan(features_l).any())
        self.assertEqual(features_l.size(), (batch_size * 4, (96 // 32) ** 2, 192))
        self.assertEqual(embedding_l.size(), (batch_size * 4, 128))

        ibot_loss = ibot.iBOTLoss(
            128,
            192,
            num_global_crops=2,
            num_local_crops=4,
            warmup_teacher_temp=0.1,
            teacher_temp=0.9,
            warmup_teacher_temp2=0.2,
            teacher_temp2=0.99,
            warmup_teacher_temp_epochs=5,
            epochs=100,
            student_temp=0.5,
            center_momentum=0.98,
            center_momentum2=0.97,
            lambda1=0.2,
            lambda2=0.1,
            mim_start_epoch=1,
        )

        loss = ibot_loss.forward(
            embedding_g,
            features_g,
            torch.rand_like(embedding_g),
            torch.rand_like(features_g),
            student_local_embedding=embedding_l,
            student_mask=masks,
            epoch=2,
        )

        self.assertFalse(torch.isnan(loss["all"]).any())
        self.assertFalse(torch.isnan(loss["embedding"]).any())
        self.assertFalse(torch.isnan(loss["features"]).any())

        self.assertEqual(loss["all"].ndim, 0)
        self.assertEqual(loss["embedding"].ndim, 0)
        self.assertEqual(loss["features"].ndim, 0)

    def test_ibot_moe_training_output(self) -> None:
        batch_size = 8
        global_size = (32, 32)
        local_size = (16, 16)
        backbone = registry.net_factory(
            "vit_moe_t16_4e1s1p_2k_last1o1",
            0,
            config={
                "num_layers": 2,
                "num_heads": 2,
                "hidden_dim": 16,
                "mlp_dim": 32,
                "drop_path_rate": 0.0,
                "moe_expert_width": 8,
                "moe_last_n_layers": 1,
            },
            size=global_size,
        )
        backbone.set_dynamic_size()
        net = ibot.iBOT(
            backbone,
            config={
                "out_dim": 32,
                "norm_last_layer": False,
                "num_layers": 2,
                "hidden_dim": 32,
                "bottleneck_dim": 16,
                "patch_out_dim": 48,
                "shared_head": False,
            },
        )
        net.train()

        images = [
            torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *global_size),
            torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *global_size),
            torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *local_size),
            torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *local_size),
        ]
        global_seq_len = (global_size[0] // backbone.max_stride) * (global_size[1] // backbone.max_stride)
        masks = torch.zeros(batch_size * 2, global_seq_len)
        masks[:, ::2] = 1
        embedding, features, moe_training_output = net(
            torch.concat(images[:2], dim=0), masks, return_moe_training_output=True
        )
        local_embedding, local_features, local_moe_training_output = net(
            torch.concat(images[2:], dim=0), None, return_keys="embedding", return_moe_training_output=True
        )
        moe_training_output = combine_moe_training_outputs(
            moe_training_output, local_moe_training_output, additional_loss_weight=0.1
        )
        output = torch.concat((embedding, local_embedding), dim=0)

        self.assertEqual(output.size(), (batch_size * len(images), 32))
        self.assertEqual(features.size(), (batch_size * 2, global_seq_len, 48))
        self.assertIsNone(local_features)
        self.assertTrue(torch.isfinite(output).all().item())
        self.assertTrue(torch.isfinite(features).all().item())
        for value in moe_training_output.values():
            self.assertTrue(torch.isfinite(value).all().item())

        local_seq_len = (local_size[0] // backbone.max_stride) * (local_size[1] // backbone.max_stride)
        self.assertEqual(moe_training_output["auxiliary_loss"].ndim, 0)
        self.assertEqual(moe_training_output["expert_loads"].size(), (1, 4))
        self.assertEqual(
            moe_training_output["expert_loads"].sum(),
            batch_size * 2 * (2 * global_seq_len + 2 * local_seq_len),
        )

        loss = output.square().mean() + features.square().mean()
        (loss + moe_training_output["auxiliary_loss"]).backward()
        router_grad = backbone.encoder.block[0].mlp.router.gate.weight.grad
        self.assertIsNotNone(router_grad)
        self.assertTrue(torch.isfinite(router_grad).all().item())
        self.assertIsNotNone(net.mask_token.grad)
        self.assertTrue(torch.isfinite(net.mask_token.grad).all().item())

    def test_lejepa(self) -> None:
        batch_size = 4
        size = (128, 128)
        local_size = (96, 96)

        backbone = registry.net_factory("vit_t16", 0, size=size)
        backbone.set_dynamic_size()
        backbone_state = copy.deepcopy(backbone.state_dict())
        net = lejepa.LeJEPA(
            backbone,
            config={
                "projection_dim": 96,
                "projection_hidden_dim": 192,
                "projection_layers": 2,
                "num_global_crops": 2,
                "loss_lambda": 0.02,
                "num_slices": 32,
                "num_knots": 9,
                "t_max": 3.0,
            },
        )

        # SSL construction must not replace the backbone or modify its state
        self.assertIs(net.backbone, backbone)
        ssl_backbone_state = net.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: f"LeJEPA modified backbone state '{name}' during construction:\n{msg}",
            )

        del backbone_state

        images = [
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *size)),
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *size)),
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *local_size)),
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *local_size)),
        ]

        loss, sigreg_loss, inv_loss = net(images)

        self.assertFalse(torch.isnan(loss).any())
        self.assertFalse(torch.isnan(sigreg_loss).any())
        self.assertFalse(torch.isnan(inv_loss).any())

        self.assertEqual(loss.ndim, 0)
        self.assertEqual(sigreg_loss.ndim, 0)
        self.assertEqual(inv_loss.ndim, 0)

        proj = torch.rand((len(images), batch_size, 96))
        sigreg_a = lejepa.SIGReg(num_knots=9, num_slices=32, t_max=3.0)
        sigreg_b = lejepa.SIGReg(num_knots=9, num_slices=32, t_max=3.0)
        sigreg_b.load_state_dict(sigreg_a.state_dict())

        torch.manual_seed(123)
        stat_a = sigreg_a(proj)
        torch.manual_seed(456)
        stat_b = sigreg_b(proj)

        self.assertTrue(torch.allclose(stat_a, stat_b))
        self.assertEqual(sigreg_a.slice_step.item(), 1)
        self.assertEqual(sigreg_b.slice_step.item(), 1)

    def test_lejepa_moe_training_output(self) -> None:
        batch_size = 4
        size = (32, 32)
        local_size = (16, 16)
        local_crops_number = 2
        backbone = registry.net_factory(
            "vit_moe_t16_4e1s1p_2k_last1o1",
            0,
            config={
                "num_layers": 2,
                "num_heads": 2,
                "hidden_dim": 16,
                "mlp_dim": 32,
                "drop_path_rate": 0.0,
                "moe_expert_width": 8,
                "moe_last_n_layers": 1,
            },
            size=size,
        )
        backbone.set_dynamic_size()
        net = lejepa.LeJEPA(
            backbone,
            config={
                "projection_dim": 16,
                "projection_hidden_dim": 32,
                "projection_layers": 1,
                "num_global_crops": 2,
                "loss_lambda": 0.02,
                "num_slices": 8,
                "num_knots": 9,
                "t_max": 3.0,
            },
        )
        net.train()

        images = [
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *size)),
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *size)),
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *local_size)),
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *local_size)),
        ]
        loss, sigreg_loss, inv_loss, moe_training_output = net(images, return_moe_training_output=True)

        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(torch.isfinite(sigreg_loss).item())
        self.assertTrue(torch.isfinite(inv_loss).item())
        for value in moe_training_output.values():
            self.assertTrue(torch.isfinite(value).all().item())

        seq_len = (size[0] // backbone.max_stride) * (size[1] // backbone.max_stride)
        local_seq_len = (local_size[0] // backbone.max_stride) * (local_size[1] // backbone.max_stride)
        self.assertEqual(moe_training_output["auxiliary_loss"].ndim, 0)
        self.assertEqual(moe_training_output["expert_loads"].size(), (1, 4))
        self.assertEqual(
            moe_training_output["expert_loads"].sum(),
            batch_size * (2 * seq_len + local_crops_number * local_seq_len) * 2,
        )

        (loss + moe_training_output["auxiliary_loss"]).backward()
        router_grad = backbone.encoder.block[0].mlp.router.gate.weight.grad
        self.assertIsNotNone(router_grad)
        self.assertTrue(torch.isfinite(router_grad).all().item())

    def test_mmcr(self) -> None:
        batch_size = 4
        backbone = registry.net_factory("resnet_v1_50", 0)
        backbone_state = copy.deepcopy(backbone.state_dict())
        net = mmcr.MMCR(backbone, config={"projector_dims": [512, 512, 512]})

        # SSL construction must not replace the backbone or modify its state
        self.assertIs(net.backbone, backbone)
        self.assertIs(net.encoder.backbone, backbone)
        self.assertIsNot(net.momentum_encoder.backbone, backbone)
        ssl_backbone_state = net.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: f"MMCR modified backbone state '{name}' during construction:\n{msg}",
            )

        del backbone_state

        mmcr_loss = mmcr.MMCRMomentumLoss(0.0, 2)

        # Test network
        out, out_m = net(torch.rand((batch_size, 2, DEFAULT_NUM_CHANNELS, 128, 128)))
        self.assertFalse(torch.isnan(out).any())
        self.assertEqual(out.ndim, 2)
        self.assertFalse(torch.isnan(out_m).any())
        self.assertEqual(out_m.ndim, 2)

        # Test loss
        loss = mmcr_loss(out, out_m)
        self.assertFalse(torch.isnan(loss).any())
        self.assertEqual(loss.ndim, 0)

    def test_mmcr_naflex(self) -> None:
        batch_size = 4
        n_aug = 2
        patch_size = 4
        backbone = registry.net_factory(
            "naflex_vit_t16",
            0,
            config={
                "patch_size": patch_size,
                "num_layers": 2,
                "num_heads": 2,
                "hidden_dim": 16,
                "mlp_dim": 32,
                "drop_path_rate": 0.0,
            },
            size=(16, 16),
        )
        net = mmcr.MMCR(backbone, config={"projector_dims": [16, 16, 16]})
        net.eval()

        patch_dim = DEFAULT_NUM_CHANNELS * patch_size**2
        patches1 = torch.rand((batch_size, 6, patch_dim))
        grid_sizes1 = torch.tensor([[2, 2], [2, 3], [3, 2], [1, 4]])
        valid_mask1 = torch.arange(6).unsqueeze(0) < grid_sizes1.prod(dim=1, keepdim=True)
        patches2 = torch.rand((batch_size, 8, patch_dim))
        grid_sizes2 = torch.tensor([[2, 4], [4, 2], [3, 2], [2, 2]])
        valid_mask2 = torch.arange(8).unsqueeze(0) < grid_sizes2.prod(dim=1, keepdim=True)

        with torch.inference_mode():
            z, z_m = net(
                [patches1, patches2],
                grid_sizes=[grid_sizes1, grid_sizes2],
                valid_masks=[valid_mask1, valid_mask2],
            )
            expected_z = torch.stack(
                [
                    net.encoder(patches1, grid_sizes=grid_sizes1, valid_mask=valid_mask1),
                    net.encoder(patches2, grid_sizes=grid_sizes2, valid_mask=valid_mask2),
                ],
                dim=1,
            ).flatten(0, 1)

            changed_patches1 = patches1.clone()
            changed_patches1[~valid_mask1] = torch.rand_like(changed_patches1[~valid_mask1])
            changed_patches2 = patches2.clone()
            changed_patches2[~valid_mask2] = torch.rand_like(changed_patches2[~valid_mask2])
            changed_z, changed_z_m = net(
                [changed_patches1, changed_patches2],
                grid_sizes=[grid_sizes1, grid_sizes2],
                valid_masks=[valid_mask1, valid_mask2],
            )

        self.assertTrue(torch.isfinite(z).all().item())
        self.assertTrue(torch.isfinite(z_m).all().item())
        self.assertEqual(z.size(), (batch_size * n_aug, 16))
        self.assertEqual(z_m.size(), (batch_size * n_aug, 16))
        torch.testing.assert_close(z, expected_z)
        torch.testing.assert_close(changed_z, z)
        torch.testing.assert_close(changed_z_m, z_m)

        loss = mmcr.MMCRMomentumLoss(0.0, n_aug)(z, z_m)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(loss.ndim, 0)

    def test_mmcr_moe_training_output(self) -> None:
        batch_size = 4
        n_aug = 2
        size = (32, 32)
        backbone = registry.net_factory(
            "vit_moe_t16_4e1s1p_2k_last1o1",
            0,
            config={
                "num_layers": 2,
                "num_heads": 2,
                "hidden_dim": 16,
                "mlp_dim": 32,
                "drop_path_rate": 0.0,
                "moe_expert_width": 8,
                "moe_last_n_layers": 1,
            },
            size=size,
        )
        net = mmcr.MMCR(backbone, config={"projector_dims": [16, 16, 16]})
        net.train()

        z, z_m, moe_training_output = net(
            torch.rand(batch_size, n_aug, DEFAULT_NUM_CHANNELS, *size),
            return_moe_training_output=True,
        )
        loss = mmcr.MMCRMomentumLoss(0.0, n_aug)(z, z_m)

        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(loss.ndim, 0)
        for value in moe_training_output.values():
            self.assertTrue(torch.isfinite(value).all().item())

        seq_len = (size[0] // backbone.max_stride) * (size[1] // backbone.max_stride)
        self.assertEqual(moe_training_output["auxiliary_loss"].ndim, 0)
        self.assertEqual(moe_training_output["expert_loads"].size(), (1, 4))
        self.assertEqual(moe_training_output["expert_loads"].sum(), batch_size * n_aug * seq_len * 2)

        (loss + moe_training_output["auxiliary_loss"]).backward()
        router_grad = backbone.encoder.block[0].mlp.router.gate.weight.grad
        self.assertIsNotNone(router_grad)
        self.assertTrue(torch.isfinite(router_grad).all().item())

    def test_nepa(self) -> None:
        batch_size = 4
        size = (128, 128)
        backbone = registry.net_factory("vit_t16", 0, size=size)
        backbone_state = copy.deepcopy(backbone.state_dict())
        net = nepa.NEPA(backbone, config={"shift": True})

        # SSL construction must not replace the backbone or modify its state
        self.assertIs(net.backbone, backbone)
        ssl_backbone_state = net.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: f"NEPA modified backbone state '{name}' during construction:\n{msg}",
            )

        del backbone_state

        self.assertTrue(net.backbone.encoder.is_causal)

        out = net(torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *size)))
        self.assertFalse(torch.isnan(out["loss"]).any())
        self.assertEqual(out["loss"].ndim, 0)

        net_no_shift = nepa.NEPA(backbone, config={"shift": False})
        out_no_shift = net_no_shift(torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *size)))
        self.assertFalse(torch.isnan(out_no_shift["loss"]).any())
        self.assertEqual(out_no_shift["loss"].ndim, 0)

    def test_nepa_prediction_loss_valid_mask(self) -> None:
        pred = torch.rand((2, 4, 8))
        target = torch.rand((2, 4, 8))
        valid_mask = torch.tensor([[True, True, False, False], [True, True, True, False]])

        for shift in (False, True):
            with self.subTest(shift=shift):
                loss = nepa.prediction_loss(pred, target, shift=shift, valid_mask=valid_mask)
                normalized_pred = F.normalize(pred.float(), dim=-1)
                normalized_target = F.normalize(target.float(), dim=-1)
                loss_mask = valid_mask
                if shift is True:
                    token_loss = -(normalized_pred[:, :-1] * normalized_target[:, 1:]).sum(dim=-1)
                    loss_mask = valid_mask[:, :-1] & valid_mask[:, 1:]
                else:
                    token_loss = -(normalized_pred * normalized_target).sum(dim=-1)

                torch.testing.assert_close(loss, token_loss[loss_mask].mean())

        empty_loss = nepa.prediction_loss(pred[:, :1], target[:, :1], shift=True, valid_mask=valid_mask[:, :1])
        self.assertEqual(empty_loss.item(), 0.0)

    def test_nepa_naflex(self) -> None:
        patch_size = 16
        backbone = registry.net_factory("naflex_vit_t16", 0, size=(patch_size, 2 * patch_size))
        net = nepa.NEPA(backbone, config={"shift": True})
        patches = torch.rand((2, 2, DEFAULT_NUM_CHANNELS * patch_size**2))
        grid_sizes = torch.tensor([[1, 2], [1, 1]])
        valid_mask = torch.tensor([[True, True], [True, False]])

        out = net(patches, grid_sizes=grid_sizes, valid_mask=valid_mask)

        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertEqual(out["loss"].ndim, 0)

    def test_nepa_moe_training_output(self) -> None:
        batch_size = 8
        size = (128, 128)
        backbone = registry.net_factory("vit_vmoe_vs32_8e_2k_last2s2", 0, size=size)
        net = nepa.NEPA(backbone, config={"shift": True})
        net.train()

        out = net(torch.rand((batch_size, DEFAULT_NUM_CHANNELS, *size)), return_moe_training_output=True)

        self.assertIn("loss", out)
        self.assertFalse(torch.isnan(out["loss"]).any())
        self.assertEqual(out["loss"].ndim, 0)
        moe_training_output = out["moe_training_output"]
        for value in moe_training_output.values():
            self.assertFalse(torch.isnan(value).any())

        self.assertEqual(moe_training_output["auxiliary_loss"].ndim, 0)
        self.assertIn("expert_loads", moe_training_output)

    def test_simclr(self) -> None:
        batch_size = 4
        backbone = registry.net_factory("resnet_v2_18", 0)
        backbone_state = copy.deepcopy(backbone.state_dict())
        net = simclr.SimCLR(
            backbone,
            config={
                "projection_dim": 96,
                "projection_hidden_dim": 128,
                "temperature": 0.1,
            },
        )

        # SSL construction must not replace the backbone or modify its state
        self.assertIs(net.backbone, backbone)
        ssl_backbone_state = net.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: f"SimCLR modified backbone state '{name}' during construction:\n{msg}",
            )

        del backbone_state

        # Test network
        out = net(
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 128, 128)),
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 128, 128)),
        )
        self.assertFalse(torch.isnan(out).any())
        self.assertEqual(out.ndim, 0)
        out.backward()

    def test_simclr_moe_training_output(self) -> None:
        batch_size = 4
        size = (32, 32)
        backbone = registry.net_factory(
            "vit_moe_t16_4e1s1p_2k_last1o1",
            0,
            config={
                "num_layers": 2,
                "num_heads": 2,
                "hidden_dim": 16,
                "mlp_dim": 32,
                "drop_path_rate": 0.0,
                "moe_expert_width": 8,
                "moe_last_n_layers": 1,
            },
            size=size,
        )
        net = simclr.SimCLR(
            backbone,
            config={
                "projection_dim": 16,
                "projection_hidden_dim": 16,
                "temperature": 0.1,
            },
        )
        net.train()

        loss, moe_training_output = net(
            torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *size),
            torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *size),
            return_moe_training_output=True,
        )

        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(loss.ndim, 0)
        for value in moe_training_output.values():
            self.assertTrue(torch.isfinite(value).all().item())

        seq_len = (size[0] // backbone.max_stride) * (size[1] // backbone.max_stride)
        self.assertEqual(moe_training_output["auxiliary_loss"].ndim, 0)
        self.assertEqual(moe_training_output["expert_loads"].size(), (1, 4))
        self.assertEqual(moe_training_output["expert_loads"].sum(), batch_size * 2 * seq_len * 2)

        (loss + moe_training_output["auxiliary_loss"]).backward()
        router_grad = backbone.encoder.block[0].mlp.router.gate.weight.grad
        self.assertIsNotNone(router_grad)
        self.assertTrue(torch.isfinite(router_grad).all().item())

    def test_simdino_v2(self) -> None:
        batch_size = 2
        size = (32, 32)
        local_size = (16, 16)
        backbone_config = {
            "num_layers": 2,
            "num_heads": 2,
            "hidden_dim": 16,
            "mlp_dim": 32,
            "drop_path_rate": 0.0,
        }
        ssl_config = {
            "dino_out_dim": None,
            "ibot_out_dim": None,
            "use_bn": False,
            "num_layers": 2,
            "hidden_dim": 32,
            "head_bottleneck_dim": 8,
        }

        for ibot_separate_head in (False, True):
            with self.subTest(ibot_separate_head=ibot_separate_head):
                student_backbone = registry.net_factory("vit_t16", 0, config=backbone_config, size=size)
                teacher_backbone = registry.net_factory("vit_t16", 0, config=backbone_config, size=size)
                student_backbone.set_dynamic_size()

                config = {**ssl_config, "ibot_separate_head": ibot_separate_head}
                student = simdino_v2.SimDINOv2Student(student_backbone, config=config)
                teacher = simdino_v2.SimDINOv2Teacher(teacher_backbone, config=config)
                teacher.load_state_dict(student.state_dict())

                self.assertIsInstance(student.dino_head.last_layer, torch.nn.Identity)
                self.assertIsInstance(teacher.dino_head.last_layer, torch.nn.Identity)
                if student.ibot_head is not None:
                    self.assertIsInstance(student.ibot_head.last_layer, torch.nn.Identity)
                    self.assertIsNotNone(teacher.ibot_head)
                    assert teacher.ibot_head is not None
                    self.assertIsInstance(teacher.ibot_head.last_layer, torch.nn.Identity)

                global_crops = torch.rand(batch_size * 2, DEFAULT_NUM_CHANNELS, *size)
                local_crops = torch.rand(batch_size * 2, DEFAULT_NUM_CHANNELS, *local_size)
                seq_len = (size[0] // student_backbone.max_stride) * (size[1] // student_backbone.max_stride)
                masks = torch.zeros(batch_size * 2, seq_len, dtype=torch.bool)
                masks[:, 0] = True
                mask_indices_list = masks.flatten().nonzero().flatten()
                upper_bound = mask_indices_list.numel() + 2

                with torch.no_grad():
                    teacher_embedding_after_head, teacher_masked_patch_tokens_after_head = teacher(
                        global_crops, 2, upper_bound=upper_bound, mask_indices_list=mask_indices_list
                    )
                student_output = student(global_crops, local_crops, masks, upper_bound, mask_indices_list)
                student_global_embedding_after_head = student_output["global_embedding_after_head"]
                student_local_embedding_after_head = student_output["local_embedding_after_head"]
                student_global_masked_patch_tokens_after_head = student_output["global_masked_patch_tokens_after_head"]

                self.assertEqual(teacher_embedding_after_head.size(), (batch_size * 2, 8))
                self.assertEqual(teacher_masked_patch_tokens_after_head.size(), (mask_indices_list.numel(), 8))
                self.assertEqual(student_global_embedding_after_head.size(), (batch_size * 2, 8))
                self.assertEqual(student_local_embedding_after_head.size(), (batch_size * 2, 8))
                self.assertEqual(student_global_masked_patch_tokens_after_head.size(), (mask_indices_list.numel(), 8))
                torch.testing.assert_close(teacher_embedding_after_head.norm(dim=-1), torch.ones(batch_size * 2))
                torch.testing.assert_close(
                    teacher_masked_patch_tokens_after_head.norm(dim=-1), torch.ones(mask_indices_list.numel())
                )

                # The DINO v2 teacher reverses global views for cross-entropy. SimDINO v2 restores
                # the input order because matching views are excluded explicitly by the MCR loss
                teacher_mask = torch.zeros(batch_size * 2, seq_len)
                with torch.no_grad():
                    teacher_out = teacher.backbone.masked_encoding_retention(
                        global_crops, mask=teacher_mask, return_keys="all"
                    )
                    expected_teacher_embedding = teacher.dino_head(teacher_out["embedding"])

                torch.testing.assert_close(teacher_embedding_after_head, expected_teacher_embedding)

                # Loss
                dino_loss = simdino_v2.MCRLoss()
                ibot_patch_loss = simdino_v2.CosinePatchLoss()

                # DINO loss
                loss_dino, _, _ = dino_loss(
                    list(student_global_embedding_after_head.chunk(2))
                    + list(student_local_embedding_after_head.chunk(2)),
                    list(teacher_embedding_after_head.chunk(2)),
                )

                # iBOT loss
                loss_ibot_patch = ibot_patch_loss(
                    student_global_masked_patch_tokens_after_head,
                    teacher_masked_patch_tokens_after_head,
                    masks,
                )
                loss = loss_dino + loss_ibot_patch
                self.assertTrue(torch.isfinite(loss).item())
                loss.backward()
                for param in student.dino_head.parameters():
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all().item())

    def test_sscd(self) -> None:
        batch_size = 4
        backbone = registry.net_factory("resnet_v2_18", 512)
        backbone_state = copy.deepcopy(backbone.state_dict())
        net = sscd.SSCD(backbone, config={"replace_pooling": True})

        # SSL construction may replace parameter-free pooling, but must preserve backbone state
        self.assertIs(net.backbone, backbone)
        ssl_backbone_state = net.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: f"SSCD modified backbone state '{name}' during construction:\n{msg}",
            )

        del backbone_state

        out = net(torch.rand(batch_size, DEFAULT_NUM_CHANNELS, 128, 128))
        self.assertFalse(torch.isnan(out).any())
        self.assertEqual(out.ndim, 2)

    def test_vicreg(self) -> None:
        batch_size = 4
        backbone = registry.net_factory("resnet_v1_18", 0)
        backbone_state = copy.deepcopy(backbone.state_dict())
        net = vicreg.VICReg(
            backbone,
            config={
                "mlp_dim": 128,
                "batch_size": batch_size,
                "sim_coeff": 0.1,
                "std_coeff": 0.1,
                "cov_coeff": 0.1,
            },
        )

        # SSL construction must not replace the backbone or modify its state
        self.assertIs(net.backbone, backbone)
        ssl_backbone_state = net.backbone.state_dict()
        unexpected_keys = ssl_backbone_state.keys() - backbone_state.keys()
        self.assertSetEqual(set(unexpected_keys), set())
        for name, value in ssl_backbone_state.items():
            torch.testing.assert_close(
                value,
                backbone_state[name],
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda msg, name=name: f"VICReg modified backbone state '{name}' during construction:\n{msg}",
            )

        del backbone_state

        # Test network
        out = net(
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 128, 128)),
            torch.rand((batch_size, DEFAULT_NUM_CHANNELS, 128, 128)),
        )
        self.assertFalse(torch.isnan(out).any())
        self.assertEqual(out.ndim, 0)
        out.backward()

    def test_vicreg_naflex(self) -> None:
        batch_size = 4
        patch_size = 4
        backbone = registry.net_factory(
            "naflex_vit_t16",
            0,
            config={
                "patch_size": patch_size,
                "num_layers": 2,
                "num_heads": 2,
                "hidden_dim": 16,
                "mlp_dim": 32,
                "drop_path_rate": 0.0,
            },
            size=(16, 16),
        )
        net = vicreg.VICReg(
            backbone,
            config={
                "mlp_dim": 16,
                "sim_coeff": 0.1,
                "std_coeff": 0.1,
                "cov_coeff": 0.1,
                "sync_batches": False,
            },
        )
        net.eval()

        patch_dim = DEFAULT_NUM_CHANNELS * patch_size**2
        patches1 = torch.rand((batch_size, 6, patch_dim))
        grid_sizes1 = torch.tensor([[2, 2], [2, 3], [3, 2], [1, 4]])
        valid_mask1 = torch.arange(6).unsqueeze(0) < grid_sizes1.prod(dim=1, keepdim=True)
        patches2 = torch.rand((batch_size, 8, patch_dim))
        grid_sizes2 = torch.tensor([[2, 4], [4, 2], [3, 2], [2, 2]])
        valid_mask2 = torch.arange(8).unsqueeze(0) < grid_sizes2.prod(dim=1, keepdim=True)

        with torch.inference_mode():
            out = net(
                patches1,
                patches2,
                grid_sizes1=grid_sizes1,
                valid_mask1=valid_mask1,
                grid_sizes2=grid_sizes2,
                valid_mask2=valid_mask2,
            )

            changed_patches1 = patches1.clone()
            changed_patches1[~valid_mask1] = torch.rand_like(changed_patches1[~valid_mask1])
            changed_patches2 = patches2.clone()
            changed_patches2[~valid_mask2] = torch.rand_like(changed_patches2[~valid_mask2])
            changed_out = net(
                changed_patches1,
                changed_patches2,
                grid_sizes1=grid_sizes1,
                valid_mask1=valid_mask1,
                grid_sizes2=grid_sizes2,
                valid_mask2=valid_mask2,
            )

        self.assertTrue(torch.isfinite(out).all().item())
        self.assertEqual(out.ndim, 0)
        torch.testing.assert_close(changed_out, out)

    def test_vicreg_moe_training_output(self) -> None:
        batch_size = 8
        size = (32, 32)
        backbone = registry.net_factory(
            "vit_moe_t16_4e1s1p_2k_last1o1",
            0,
            config={
                "num_layers": 2,
                "num_heads": 2,
                "hidden_dim": 16,
                "mlp_dim": 32,
                "drop_path_rate": 0.0,
                "moe_expert_width": 8,
                "moe_last_n_layers": 1,
            },
            size=size,
        )
        net = vicreg.VICReg(
            backbone,
            config={
                "mlp_dim": 16,
                "sim_coeff": 0.1,
                "std_coeff": 0.1,
                "cov_coeff": 0.1,
                "sync_batches": False,
            },
        )
        net.train()

        loss, moe_training_output = net(
            torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *size),
            torch.rand(batch_size, DEFAULT_NUM_CHANNELS, *size),
            return_moe_training_output=True,
        )

        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(loss.ndim, 0)
        for value in moe_training_output.values():
            self.assertTrue(torch.isfinite(value).all().item())

        seq_len = (size[0] // backbone.max_stride) * (size[1] // backbone.max_stride)
        self.assertEqual(moe_training_output["auxiliary_loss"].ndim, 0)
        self.assertEqual(moe_training_output["expert_loads"].size(), (1, 4))
        self.assertEqual(moe_training_output["expert_loads"].sum(), batch_size * 2 * seq_len * 2)

        (loss + moe_training_output["auxiliary_loss"]).backward()
        router_grad = backbone.encoder.block[0].mlp.router.gate.weight.grad
        self.assertIsNotNone(router_grad)
        self.assertTrue(torch.isfinite(router_grad).all().item())
