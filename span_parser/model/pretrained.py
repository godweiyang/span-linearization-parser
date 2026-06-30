"""Factories that load ELMo / BERT / XLNet on demand.

Importing these heavyweight libraries is deferred to call time so that the
package can be imported without them installed.
"""

from __future__ import annotations


def get_elmo_class():
    # Avoid a hard dependency by only importing Elmo if it's being used.
    from allennlp.modules.elmo import Elmo

    class ModElmo(Elmo):
        def forward(self, inputs):
            """Unlike Elmo.forward, return vectors for bos/eos tokens.

            This modified version does not support extra tensor dimensions.

            Parameters
            ----------
            inputs : torch.Tensor
                Shape ``(batch_size, timesteps, 50)`` of character ids
                representing the current batch.

            Returns
            -------
            Dict with keys:
            ``'elmo_representations'``: list of ``torch.Tensor``
                A ``num_output_representations`` list of ELMo representations
                for the input sequence. Each representation is shape
                ``(batch_size, timesteps + 2, embedding_dim)``.
            ``'mask'``: ``torch.Tensor``
                Shape ``(batch_size, timesteps + 2)`` long tensor with mask.
            """
            original_shape = inputs.size()
            timesteps, num_characters = original_shape[-2:]
            assert len(original_shape) == 3, "Only 3D tensors supported here"
            reshaped_inputs = inputs

            # run the biLM
            bilm_output = self._elmo_lstm(reshaped_inputs)
            layer_activations = bilm_output["activations"]
            mask_with_bos_eos = bilm_output["mask"]

            # compute the elmo representations
            representations = []
            for i in range(len(self._scalar_mixes)):
                scalar_mix = getattr(self, f"scalar_mix_{i}")
                representation_with_bos_eos = scalar_mix(
                    layer_activations, mask_with_bos_eos
                )
                # We don't remove bos/eos here!
                representations.append(self._dropout(representation_with_bos_eos))

            return {
                "elmo_representations": representations,
                "mask": mask_with_bos_eos,
            }

    return ModElmo


def get_xlnet(xlnet_model, xlnet_do_lower_case):
    # Avoid a hard dependency on XLNet by only importing it if it's being used.
    from transformers import XLNetModel, XLNetTokenizer

    tokenizer = XLNetTokenizer.from_pretrained(
        xlnet_model, do_lower_case=xlnet_do_lower_case
    )
    xlnet = XLNetModel.from_pretrained(xlnet_model)

    return tokenizer, xlnet


def get_bert(bert_model_path, bert_do_lower_case):
    # Avoid a hard dependency on BERT by only importing it if it's being used.
    from transformers import BertModel, BertTokenizer

    tokenizer = BertTokenizer.from_pretrained(
        bert_model_path, do_lower_case=bert_do_lower_case
    )
    bert = BertModel.from_pretrained(bert_model_path)
    return tokenizer, bert
