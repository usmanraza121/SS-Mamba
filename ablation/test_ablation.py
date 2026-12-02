import unittest

import torch

from ablation.SSMamba import SSMamba
from ablation.SSMambaTrainer import AblationLoss
from neural_methods.loss.TorchLossComputer import Neg_Pearson
from neural_methods.model.SSMamba import SSMamba as OriginalSSMamba


class AblationLossTests(unittest.TestCase):
    def test_temporal_and_mse_losses(self):
        prediction = torch.tensor([1.0, 0.0, -1.0, 0.5], requires_grad=True)
        target = torch.tensor([0.5, 0.5, -0.5, -0.5])
        temporal = AblationLoss("temporal")(prediction, target, 0, 30, 0)
        expected = 0.2 * Neg_Pearson()(prediction.view(1, -1), target.view(1, -1))
        torch.testing.assert_close(temporal, expected)
        mse = AblationLoss("mse")(prediction, target, 0, 30, 0)
        torch.testing.assert_close(mse, torch.nn.functional.mse_loss(prediction, target))
        (temporal + mse).backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())


@unittest.skipUnless(torch.cuda.is_available(), "SS-Mamba requires CUDA")
class AblationModelTests(unittest.TestCase):
    def test_full_model_matches_original(self):
        torch.manual_seed(100)
        original = OriginalSSMamba(depth=1).cuda().eval()
        torch.manual_seed(100)
        copied = SSMamba(depth=1).cuda().eval()
        original_state = original.state_dict()
        copied_state = copied.state_dict()
        self.assertEqual(original_state.keys(), copied_state.keys())
        for key in original_state:
            torch.testing.assert_close(original_state[key], copied_state[key], rtol=0, atol=0)
        x = torch.randn(1, 32, 3, 32, 32, device="cuda")
        with torch.no_grad():
            torch.testing.assert_close(original(x), copied(x), rtol=0, atol=0)

    def test_variants_run_forward_and_backward(self):
        variants = [
            {"symmetric_encoder": True},
            {"use_case": False},
            {"use_satr": False},
            {"use_satr": False, "use_case": False},
        ]
        for options in variants:
            with self.subTest(options=options):
                torch.manual_seed(100)
                model = SSMamba(depth=1, **options).cuda().train()
                if options.get("symmetric_encoder"):
                    self.assertFalse(model.Fusion_Stem_CA.use_3d_diff)
                    self.assertFalse(model.Fusion_Stem_SA.use_3d_diff)
                if options.get("use_case") is False:
                    self.assertIsInstance(model.SA_lca, torch.nn.Identity)
                if options.get("use_satr") is False:
                    for block in list(model.blocks_CrossSA) + list(model.blocks_CrossCA):
                        self.assertFalse(block.use_satr)
                        self.assertIsInstance(block.mlp, torch.nn.Identity)
                x = torch.randn(1, 32, 3, 32, 32, device="cuda")
                output = model(x)
                self.assertEqual(output.shape, (1, 32))
                self.assertTrue(torch.isfinite(output).all())
                output.square().mean().backward()
                self.assertIsNotNone(model.ConvBlockLast.weight.grad)
                self.assertTrue(torch.isfinite(model.ConvBlockLast.weight.grad).all())


if __name__ == "__main__":
    unittest.main()
