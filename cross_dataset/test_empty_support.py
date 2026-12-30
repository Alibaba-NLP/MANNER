import unittest
from unittest.mock import Mock

import torch
from transformers import BertConfig

from models import ProtoBertForTokenClassification


class EmptySupportTest(unittest.TestCase):
    def test_background_only_support_still_uses_memory(self):
        model = ProtoBertForTokenClassification(
            BertConfig(hidden_size=4, num_attention_heads=1, intermediate_size=4,
                       num_hidden_layers=1, vocab_size=8, num_labels=2)
        )
        model.set_config(type_embedding_size=4, sample_size=1)
        hidden = torch.ones(1, 2, 4)
        model.get_span_entity_hidden = Mock(return_value=(hidden, hidden, None))
        background = torch.zeros(1, 2, dtype=torch.long)
        support = dict(label_ids=background, tag_ids=background, type_ids=background, types=["PER"])
        memory = Mock()
        memory.get_similar_memory.return_value = (torch.ones(1), [hidden[0]])
        loss, _, type_loss, *_ = model.loss_finetune(support, memory)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(type_loss.item(), 0)
        self.assertTrue(torch.equal(memory.get_similar_memory.call_args.args[0], torch.zeros(1, 4)))
        loss.backward()
        self.assertIsNotNone(model.classifier.weight.grad)
