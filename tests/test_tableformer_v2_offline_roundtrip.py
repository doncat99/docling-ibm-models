"""Exercise the native Transformers boundary without fetching model weights."""

import torch
from transformers import AutoConfig, AutoModel

from docling_ibm_models.tableformer_v2.model import TableFormerV2, TableFormerV2Config


@torch.no_grad()
def test_local_checkpoint_preserves_image_predictions_and_cached_decoding(tmp_path):
    torch.manual_seed(31)
    config = TableFormerV2Config(
        embed_dim=16,
        num_heads=2,
        ff_dim=32,
        num_decoder_layers=1,
        data_cells=[5],
    )
    model = TableFormerV2(config).eval()
    images = torch.rand(1, 3, 64, 64)
    tokens = torch.tensor([[2, 5, 6]])
    expected = model(images=images, input_ids=tokens, use_cache=False)
    assert expected.logits.shape == (1, 3, config.vocab_size)
    assert expected.predicted_bboxes.shape == (1, 4)
    assert torch.isfinite(expected.logits).all()
    assert torch.isfinite(expected.predicted_bboxes).all()

    model.save_pretrained(tmp_path)
    restored_config = AutoConfig.from_pretrained(tmp_path, local_files_only=True)
    assert isinstance(restored_config, TableFormerV2Config)
    assert restored_config.data_cells == [5]
    restored = AutoModel.from_pretrained(tmp_path, local_files_only=True).eval()
    assert isinstance(restored, TableFormerV2)
    actual = restored(images=images, input_ids=tokens, use_cache=False)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.predicted_bboxes, expected.predicted_bboxes)

    encoded = restored.encode_images(images)
    prefix = restored(encoder_outputs=encoded, input_ids=tokens[:, :2])
    continued = restored(
        encoder_outputs=encoded,
        input_ids=tokens[:, 2:],
        past_key_values=prefix.past_key_values,
    )
    torch.testing.assert_close(continued.logits, actual.logits[:, 2:])
