"""The span-based linearization chart parser."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..config import HParams
from ..constants import (
    BERT_TOKEN_MAPPING,
    CHAR_START_SENTENCE,
    CHAR_START_WORD,
    CHAR_STOP_SENTENCE,
    CHAR_STOP_WORD,
    CHAR_UNK,
    START,
    STOP,
    TAG_UNK,
    UNK,
)
from ..data import trees as trees_mod
from ..data.embeddings import load_embedding_dict
from .biaffine import BiAAttention
from .char_lstm import CharacterLSTM
from .embedding import MultiLevelEmbedding
from .encoder import Encoder
from .pretrained import get_bert, get_elmo_class, get_xlnet
from .span import SpanRep
from .tensor import DEVICE, from_numpy
from .batching import BatchIndices


class ChartParser(nn.Module):
    """End-to-end constituent parser.

    Combines an embedding layer (tag/word/char/ELMo/BERT/XLNet), a Transformer
    encoder (or an LSTM fallback), a span representation, a bi-affine head
    that scores span *left-bound* positions, and a label classifier.

    During training the predicted left-bound tree is supervised against the
    gold left-bound sequence plus the gold constituent labels; at inference
    time the same head produces a tree greedily.
    """

    def __init__(
        self,
        tag_vocab,
        word_vocab,
        label_vocab,
        char_vocab,
        hparams,
    ):
        super().__init__()
        self.spec = locals()
        self.spec.pop("self")
        self.spec.pop("__class__")
        self.spec["hparams"] = hparams.to_dict()

        self.tag_vocab = tag_vocab
        self.word_vocab = word_vocab
        self.label_vocab = label_vocab
        self.char_vocab = char_vocab

        self.hparams = hparams
        self.d_model = hparams.d_model
        self.partitioned = hparams.partitioned
        self.d_content = (self.d_model // 2) if self.partitioned else self.d_model
        self.d_positional = (hparams.d_model // 2) if self.partitioned else None

        num_embeddings_map = {
            "tags": tag_vocab.size,
            "words": word_vocab.size,
            "chars": char_vocab.size,
        }
        emb_dropouts_map = {
            "tags": hparams.tag_emb_dropout,
            "words": hparams.word_emb_dropout,
        }

        self.emb_types = []
        if hparams.use_tags:
            self.emb_types.append("tags")
        if hparams.use_words:
            self.emb_types.append("words")

        self.use_tags = hparams.use_tags

        self.morpho_emb_dropout = None

        self.char_encoder = None
        self.elmo = None
        self.bert = None
        self.xlnet = None
        ex_dim = self.d_content
        if self.hparams.use_cat:
            cun = 0
            if hparams.use_words or hparams.use_tags:
                ex_dim = ex_dim // 2  # word dim = self.d_content/2
            if hparams.use_chars_lstm:
                cun = cun + 1
            if hparams.use_elmo or hparams.use_bert or hparams.use_xlnet:
                cun = cun + 1
            if cun > 0:
                ex_dim = ex_dim // cun
        if hparams.use_chars_lstm:
            self.char_encoder = CharacterLSTM(
                num_embeddings_map["chars"],
                hparams.d_char_emb,
                ex_dim,
                char_dropout=hparams.char_lstm_input_dropout,
            )
        if hparams.use_elmo:
            self.elmo = get_elmo_class()(
                options_file="data/elmo_2x4096_512_2048cnn_2xhighway_options.json",
                weight_file="data/elmo_2x4096_512_2048cnn_2xhighway_weights.hdf5",
                num_output_representations=1,
                requires_grad=False,
                do_layer_norm=False,
                dropout=hparams.elmo_dropout,
            )
            d_elmo_annotations = 1024

            # Don't train gamma parameter for ELMo - the projection can do any
            # necessary scaling
            self.elmo.scalar_mix_0.gamma.requires_grad = False

            # Reshapes the embeddings to match the model dimension, and making
            # the projection trainable appears to improve parsing accuracy
            self.project_elmo = nn.Linear(d_elmo_annotations, ex_dim, bias=False)

        if hparams.use_xlnet:
            self.xlnet_tokenizer, self.xlnet = get_xlnet(
                hparams.xlnet_model, hparams.xlnet_do_lower_case
            )
            if hparams.bert_transliterate:
                from ..transliteration import TRANSLITERATIONS

                self.bert_transliterate = TRANSLITERATIONS[hparams.bert_transliterate]
            else:
                self.bert_transliterate = None

            d_xlnet_annotations = self.xlnet.config.d_model
            self.xlnet_max_len = 512

            self.project_xlnet = nn.Linear(d_xlnet_annotations, ex_dim, bias=False)

        if hparams.use_bert or hparams.use_bert_only:
            self.bert_tokenizer, self.bert = get_bert(
                hparams.bert_model_path, hparams.bert_do_lower_case
            )
            if hparams.bert_transliterate:
                from ..transliteration import TRANSLITERATIONS

                self.bert_transliterate = TRANSLITERATIONS[hparams.bert_transliterate]
            else:
                self.bert_transliterate = None

            d_bert_annotations = self.bert.config.hidden_size
            self.bert_max_len = self.bert.config.max_position_embeddings

            if hparams.use_bert_only:
                self.project_bert = nn.Linear(
                    d_bert_annotations, hparams.d_model, bias=False
                )
            else:
                self.project_bert = nn.Linear(d_bert_annotations, ex_dim, bias=False)
        if not hparams.use_bert_only:
            if hparams.embedding_type != "random" and hparams.use_words:
                embedd_dict, embedd_dim = load_embedding_dict(
                    hparams.embedding_type, hparams.embedding_path
                )
                scale = np.sqrt(3.0 / embedd_dim)
                table = np.zeros([word_vocab.size, embedd_dim], dtype=np.float32)
                oov = 0
                for index, word in enumerate(word_vocab.indices):
                    if word in embedd_dict:
                        embedding = embedd_dict[word]
                    else:
                        embedding = np.random.uniform(
                            -scale, scale, [1, embedd_dim]
                        ).astype(np.float32)
                        oov += 1
                    table[index, :embedd_dim] = embedding
                print(f"oov: {oov}")
                word_table_np = table
            else:
                word_table_np = None

            self.embedding = MultiLevelEmbedding(
                [num_embeddings_map[emb_type] for emb_type in self.emb_types],
                hparams.d_model,
                hparams=hparams,
                d_positional=self.d_positional,
                dropout=hparams.embedding_dropout,
                timing_dropout=hparams.timing_dropout,
                emb_dropouts_list=[
                    emb_dropouts_map[emb_type] for emb_type in self.emb_types
                ],
                extra_content_dropout=self.morpho_emb_dropout,
                max_len=hparams.sentence_max_len,
                word_table_np=word_table_np,
            )

            self.encoder = Encoder(
                hparams,
                self.embedding,
                num_layers=hparams.num_layers,
                num_heads=hparams.num_heads,
                d_kv=hparams.d_kv,
                d_ff=hparams.d_ff,
                d_positional=self.d_positional,
                relu_dropout=hparams.relu_dropout,
                residual_dropout=hparams.residual_dropout,
                attention_dropout=hparams.attention_dropout,
            )
        else:
            self.embedding = None
            self.encoder = None

        self.f_label = nn.Sequential(
            nn.Linear(hparams.d_model, hparams.d_label_hidden),
            nn.LayerNorm(hparams.d_label_hidden, eps=1e-3),
            nn.ReLU(),
            nn.Linear(hparams.d_label_hidden, label_vocab.size),
        )

        self.attention = BiAAttention(hparams)
        self.attention_1 = BiAAttention(hparams)
        self.spanrep = SpanRep(hparams)

        self.loss_fun = nn.CrossEntropyLoss(reduction="sum")

        self.to(DEVICE)

    @property
    def model(self):
        return self.state_dict()

    @classmethod
    def from_spec(cls, spec, model):
        spec = spec.copy()
        hparams = spec["hparams"]
        # Backfill defaults that may be absent from older savefiles.
        hparams.setdefault("sentence_max_len", 300)
        hparams.setdefault("use_elmo", False)
        hparams.setdefault("elmo_dropout", 0.5)
        hparams.setdefault("const_lada", 0.5)
        hparams.setdefault("use_bert", False)
        hparams.setdefault("use_bert_only", False)
        hparams.setdefault("bert_model_path", "large-uncased")
        hparams.setdefault("bert_do_lower_case", False)
        hparams.setdefault("bert_transliterate", "")
        hparams.setdefault("use_xlnet", False)
        hparams.setdefault("xlnet_model", "xlnet-large-cased")
        hparams.setdefault("xlnet_do_lower_case", False)
        hparams.setdefault("pad_left", False)

        spec["hparams"] = HParams(**hparams)
        res = cls(**spec)
        if not hparams["use_elmo"]:
            res.load_state_dict(model)
        else:
            state = {k: v for k, v in res.state_dict().items() if k not in model}
            state.update(model)
            res.load_state_dict(state)
        return res

    def split_batch(self, sentences, golds, subbatch_max_tokens: int = 3000):
        lens = np.asarray([len(s) + 2 for s in sentences], dtype=int)
        lens_argsort = np.argsort(lens).tolist()

        subbatch_size = 1
        while lens_argsort:
            if (subbatch_size == len(lens_argsort)) or (
                subbatch_size * lens[lens_argsort[subbatch_size]] > subbatch_max_tokens
            ):
                yield [sentences[i] for i in lens_argsort[:subbatch_size]], [
                    golds[i] for i in lens_argsort[:subbatch_size]
                ]
                lens_argsort = lens_argsort[subbatch_size:]
                subbatch_size = 1
            else:
                subbatch_size += 1

    # ------------------------------------------------------------------
    # Forward / decoding
    # ------------------------------------------------------------------

    def parse_batch(self, sentences, golds=None):
        # sentences: [[(tag, word), ...], ...]
        # golds:     [ParseNode, ...]
        is_train = golds is not None
        self.train(is_train)
        torch.set_grad_enabled(is_train)

        if golds is None:
            golds = [None] * len(sentences)

        # packed_len: \sum_i{len(sentence_i) + 2}
        # [(START, START)] + sentence + [(STOP, STOP)]
        packed_len = sum(len(s) + 2 for s in sentences)

        tag_idxs = np.zeros(packed_len, dtype=int)
        word_idxs = np.zeros(packed_len, dtype=int)
        batch_idxs_np = np.zeros(packed_len, dtype=int)
        i = 0
        for snum, sentence in enumerate(sentences):
            for (tag, word) in [(START, START)] + sentence + [(STOP, STOP)]:
                tag_idxs[i] = (
                    0
                    if not self.use_tags
                    else self.tag_vocab.index_or_unk(tag, TAG_UNK)
                )
                if word not in (START, STOP):
                    count = self.word_vocab.count(word)
                    if not count or (is_train and np.random.rand() < 1 / (1 + count)):
                        word = UNK
                word_idxs[i] = self.word_vocab.index(word)
                batch_idxs_np[i] = snum
                i += 1
        assert i == packed_len

        batch_idxs = BatchIndices(batch_idxs_np)

        emb_idxs_map = {
            "tags": tag_idxs,
            "words": word_idxs,
        }
        emb_idxs = [
            from_numpy(emb_idxs_map[emb_type]) for emb_type in self.emb_types
        ]
        pre_words_idxs = from_numpy(word_idxs)

        extra_content_annotations_list = []
        extra_content_annotations = None
        if self.char_encoder is not None:
            assert isinstance(self.char_encoder, CharacterLSTM)
            max_word_len = max(
                max(len(word) for _, word in s) for s in sentences
            )
            # Add 2 for start/stop tokens
            max_word_len = max(max_word_len, 3) + 2
            char_idxs_encoder = np.zeros((packed_len, max_word_len), dtype=int)
            word_lens_encoder = np.zeros(packed_len, dtype=int)
            i = 0
            for sentence in sentences:
                for (tag, word) in [(START, START)] + sentence + [(STOP, STOP)]:
                    j = 0
                    char_idxs_encoder[i, j] = self.char_vocab.index(CHAR_START_WORD)
                    j += 1
                    if word in (START, STOP):
                        char_idxs_encoder[i, j : j + 3] = self.char_vocab.index(
                            CHAR_START_SENTENCE if word == START else CHAR_STOP_SENTENCE
                        )
                        j += 3
                    else:
                        for char in word:
                            char_idxs_encoder[i, j] = self.char_vocab.index_or_unk(
                                char, CHAR_UNK
                            )
                            j += 1
                    char_idxs_encoder[i, j] = self.char_vocab.index(CHAR_STOP_WORD)
                    word_lens_encoder[i] = j + 1
                    i += 1
            assert i == packed_len

            # (packed_len, ex_dim)
            extra_content_annotations_list.append(
                self.char_encoder(char_idxs_encoder, word_lens_encoder, batch_idxs)
            )
        if self.elmo is not None:
            # See https://github.com/allenai/allennlp/blob/c3c3549887a6b1fb0bc8abf77bc820a3ab97f788/allennlp/data/token_indexers/elmo_indexer.py#L61
            # ELMO_START_SENTENCE = 256
            # ELMO_STOP_SENTENCE  = 257
            ELMO_START_WORD = 258
            ELMO_STOP_WORD = 259
            ELMO_CHAR_PAD = 260

            # Sentence start/stop tokens are added inside the ELMo module
            max_sentence_len = max(len(s) for s in sentences)
            max_word_len = 50
            char_idxs_encoder = np.zeros(
                (len(sentences), max_sentence_len, max_word_len), dtype=int
            )

            for snum, sentence in enumerate(sentences):
                for wordnum, (tag, word) in enumerate(sentence):
                    char_idxs_encoder[snum, wordnum, :] = ELMO_CHAR_PAD

                    j = 0
                    char_idxs_encoder[snum, wordnum, j] = ELMO_START_WORD
                    j += 1
                    assert word not in (START, STOP)
                    for char_id in word.encode("utf-8", "ignore")[: (max_word_len - 2)]:
                        char_idxs_encoder[snum, wordnum, j] = char_id
                        j += 1
                    char_idxs_encoder[snum, wordnum, j] = ELMO_STOP_WORD

                    # +1 for masking (everything that stays 0 is past the end of the sentence)
                    char_idxs_encoder[snum, wordnum, :] += 1

            char_idxs_encoder = from_numpy(char_idxs_encoder)

            elmo_out = self.elmo.forward(char_idxs_encoder)
            elmo_rep0 = elmo_out["elmo_representations"][0]
            elmo_mask = elmo_out["mask"]

            elmo_annotations_packed = elmo_rep0[elmo_mask.bool()].view(packed_len, -1)

            # Apply projection to match dimensionality
            extra_content_annotations_list.append(
                self.project_elmo(elmo_annotations_packed)
            )

        if self.bert is not None:
            (
                all_input_ids,
                all_input_mask,
                all_word_start_mask,
                all_word_end_mask,
                features,
            ) = self._run_bert(sentences)
            if self.encoder is not None:
                features_packed = features.masked_select(
                    all_word_end_mask.to(torch.bool).unsqueeze(-1)
                ).reshape(-1, features.shape[-1])
                # For now, just project the features from the last word piece in each word
                extra_content_annotations = self.project_bert(features_packed)

        if self.xlnet is not None:
            (
                all_input_ids,
                all_input_mask,
                all_word_start_mask,
                all_word_end_mask,
                features,
            ) = self._run_xlnet(sentences)
            features_packed = features.masked_select(
                all_word_end_mask.to(torch.bool).unsqueeze(-1)
            ).reshape(-1, features.shape[-1])
            # For now, just project the features from the last word piece in each word
            extra_content_annotations = self.project_xlnet(features_packed)

        if self.encoder is not None:
            if len(extra_content_annotations_list) > 1:
                if self.hparams.use_cat:
                    extra_content_annotations = torch.cat(
                        extra_content_annotations_list, dim=-1
                    )
                else:
                    extra_content_annotations = sum(extra_content_annotations_list)
            elif len(extra_content_annotations_list) == 1:
                extra_content_annotations = extra_content_annotations_list[0]

            annotations, _ = self.encoder(
                emb_idxs,
                pre_words_idxs,
                batch_idxs,
                extra_content_annotations=extra_content_annotations,
            )

            # (packed_len, d_model)
            if self.partitioned:
                annotations = torch.cat(
                    [annotations[:, 0::2], annotations[:, 1::2]],
                    1,
                )

            fencepost_annotations = torch.cat(
                [
                    annotations[:-1, : self.d_model // 2],
                    annotations[1:, self.d_model // 2 :],
                ],
                1,
            )

            fencepost_annotations_start = fencepost_annotations
            fencepost_annotations_end = fencepost_annotations

        else:
            assert self.bert is not None
            features = self.project_bert(features)
            fencepost_annotations_start = features.masked_select(
                all_word_start_mask.to(torch.bool).unsqueeze(-1)
            ).reshape(-1, features.shape[-1])
            fencepost_annotations_end = features.masked_select(
                all_word_end_mask.to(torch.bool).unsqueeze(-1)
            ).reshape(-1, features.shape[-1])

        fp_startpoints = batch_idxs.boundaries_np[:-1]
        fp_endpoints = batch_idxs.boundaries_np[1:] - 1

        h_span_left, h_span_right, h_label_left, h_label_right = self.spanrep(
            fencepost_annotations_end
        )

        loss = 0
        trees_out = []
        for i, (start, end) in enumerate(zip(fp_startpoints, fp_endpoints)):
            h_span_l = h_span_left[start:end, :]
            h_span_r = h_span_right[start:end, :]
            h_label_l = h_label_left[start:end, :]
            h_label_r = h_label_right[start:end, :]

            att = self.attention(h_span_l, h_span_r)
            neg_inf = torch.full(att.shape, -1e18, device=att.device)
            att = torch.triu(att, diagonal=1) + torch.tril(neg_inf)

            lbound_att = att.transpose(0, 1)[1:]
            lbound_pred = torch.argmax(lbound_att, dim=1)
            lbound_pred_list = [-1] + lbound_pred.cpu().numpy().tolist()

            if is_train:
                i_pred, j_pred = self.get_spans_by_lbound(
                    lbound_pred_list, 0, len(lbound_pred_list) - 1
                )
                label_gold = [
                    self.label_vocab.index(golds[i].oracle_label(l, r))
                    for l, r in zip(i_pred, j_pred)
                ]

                h_label = h_label_r[j_pred] - h_label_l[i_pred]
                label_scores = self.f_label(h_label)
                label_loss = self.loss_fun(
                    label_scores,
                    torch.tensor(label_gold, dtype=torch.long, device=DEVICE),
                )

                lbound_gold = [leaf.lbound for leaf in golds[i].leaves()]
                lbound_loss = self.loss_fun(
                    lbound_att,
                    torch.tensor(lbound_gold, dtype=torch.long, device=DEVICE),
                )

                loss = loss + lbound_loss + label_loss
            else:
                tree = self.decode_tree_by_lbound(
                    lbound_pred_list, h_label_l, h_label_r, sentences[i]
                )
                trees_out.append(tree)

        if is_train:
            return None, loss
        return trees_out, None

    # ------------------------------------------------------------------
    # BERT / XLNet subword encoding helpers
    # ------------------------------------------------------------------

    def _clean_words(self, sentence):
        if self.bert_transliterate is None:
            cleaned_words = []
            for _, word in sentence:
                word = BERT_TOKEN_MAPPING.get(word, word)
                if word == "n't" and cleaned_words:
                    cleaned_words[-1] = cleaned_words[-1] + "n"
                    word = "'t"
                cleaned_words.append(word)
        else:
            # When transliterating, assume that the token mapping is
            # taken care of elsewhere
            cleaned_words = [self.bert_transliterate(word) for _, word in sentence]
        return cleaned_words

    def _run_bert(self, sentences):
        all_input_ids = np.zeros((len(sentences), self.bert_max_len), dtype=int)
        all_input_mask = np.zeros((len(sentences), self.bert_max_len), dtype=int)
        all_word_start_mask = np.zeros((len(sentences), self.bert_max_len), dtype=int)
        all_word_end_mask = np.zeros((len(sentences), self.bert_max_len), dtype=int)

        subword_max_len = 0
        for snum, sentence in enumerate(sentences):
            tokens = ["[CLS]"]
            word_start_mask = [1]
            word_end_mask = [1]

            for word in self._clean_words(sentence):
                word_tokens = self.bert_tokenizer.tokenize(word)

                if len(word_tokens) == 0:
                    word = UNK
                    word_tokens = self.bert_tokenizer.tokenize(word)

                for _ in range(len(word_tokens)):
                    word_start_mask.append(0)
                    word_end_mask.append(0)
                word_start_mask[len(tokens)] = 1
                word_end_mask[-1] = 1
                tokens.extend(word_tokens)

            tokens.append("[SEP]")
            word_start_mask.append(1)
            word_end_mask.append(1)

            input_ids = self.bert_tokenizer.convert_tokens_to_ids(tokens)
            # The mask has 1 for real tokens and 0 for padding tokens. Only real
            # tokens are attended to.
            input_mask = [1] * len(input_ids)

            subword_max_len = max(subword_max_len, len(input_ids))

            all_input_ids[snum, : len(input_ids)] = input_ids
            all_input_mask[snum, : len(input_mask)] = input_mask
            all_word_start_mask[snum, : len(word_start_mask)] = word_start_mask
            all_word_end_mask[snum, : len(word_end_mask)] = word_end_mask

        all_input_ids = from_numpy(
            np.ascontiguousarray(all_input_ids[:, :subword_max_len])
        )
        all_input_mask = from_numpy(
            np.ascontiguousarray(all_input_mask[:, :subword_max_len])
        )
        all_word_start_mask = from_numpy(
            np.ascontiguousarray(all_word_start_mask[:, :subword_max_len])
        )
        all_word_end_mask = from_numpy(
            np.ascontiguousarray(all_word_end_mask[:, :subword_max_len])
        )
        bert_outputs = self.bert(all_input_ids, attention_mask=all_input_mask)

        # (snum, subword_max_len, hidden_size)
        features = bert_outputs.last_hidden_state
        return all_input_ids, all_input_mask, all_word_start_mask, all_word_end_mask, features

    def _run_xlnet(self, sentences):
        # (XLNet/GPT pattern): A + [SEP] + B + [SEP] + [CLS]
        all_input_ids = np.zeros((len(sentences), self.xlnet_max_len), dtype=int)
        all_input_mask = np.zeros((len(sentences), self.xlnet_max_len), dtype=int)
        all_word_start_mask = np.zeros((len(sentences), self.xlnet_max_len), dtype=int)
        all_word_end_mask = np.zeros((len(sentences), self.xlnet_max_len), dtype=int)

        subword_max_len = 0
        for snum, sentence in enumerate(sentences):
            tokens = []
            word_start_mask = []
            word_end_mask = []

            if not self.hparams.pad_left:
                tokens.append(self.xlnet_tokenizer.cls_token)
                word_start_mask.append(1)
                word_end_mask.append(1)

            for word in self._clean_words(sentence):
                word_tokens = self.xlnet_tokenizer.tokenize(word)
                if len(word_tokens) == 0:
                    word_tokens = [self.xlnet_tokenizer.unk_token]
                for _ in range(len(word_tokens)):
                    word_start_mask.append(0)
                    word_end_mask.append(0)
                word_start_mask[len(tokens)] = 1
                word_end_mask[-1] = 1
                tokens.extend(word_tokens)
            tokens.append(self.xlnet_tokenizer.sep_token)
            word_start_mask.append(1)
            word_end_mask.append(1)

            if self.hparams.pad_left:
                tokens.append(self.xlnet_tokenizer.cls_token)
                word_start_mask.append(1)
                word_end_mask.append(1)

            input_ids = self.xlnet_tokenizer.convert_tokens_to_ids(tokens)
            # The mask has 1 for real tokens and 0 for padding tokens. Only real
            # tokens are attended to.
            input_mask = [1] * len(input_ids)

            subword_max_len = max(subword_max_len, len(input_ids))

            if self.hparams.pad_left:
                all_input_ids[snum, self.xlnet_max_len - len(input_ids) :] = input_ids
                all_input_mask[snum, self.xlnet_max_len - len(input_mask) :] = input_mask
                all_word_start_mask[snum, self.xlnet_max_len - len(word_start_mask) :] = word_start_mask
                all_word_end_mask[snum, self.xlnet_max_len - len(word_end_mask) :] = word_end_mask
            else:
                all_input_ids[snum, : len(input_ids)] = input_ids
                all_input_mask[snum, : len(input_mask)] = input_mask
                all_word_start_mask[snum, : len(word_start_mask)] = word_start_mask
                all_word_end_mask[snum, : len(word_end_mask)] = word_end_mask

        if self.hparams.pad_left:
            slice_ = slice(self.xlnet_max_len - subword_max_len, None)
        else:
            slice_ = slice(0, subword_max_len)

        all_input_ids = from_numpy(np.ascontiguousarray(all_input_ids[:, slice_]))
        all_input_mask = from_numpy(np.ascontiguousarray(all_input_mask[:, slice_]))
        all_word_start_mask = from_numpy(np.ascontiguousarray(all_word_start_mask[:, slice_]))
        all_word_end_mask = from_numpy(np.ascontiguousarray(all_word_end_mask[:, slice_]))

        transformer_outputs = self.xlnet(all_input_ids, attention_mask=all_input_mask)
        features = transformer_outputs.last_hidden_state
        return all_input_ids, all_input_mask, all_word_start_mask, all_word_end_mask, features

    # ------------------------------------------------------------------
    # Tree decoding
    # ------------------------------------------------------------------

    def get_spans_by_lbound(self, lbound, left, right):
        included_i = [0] * (2 * len(lbound) + 5)
        included_j = [0] * (2 * len(lbound) + 5)
        stack_i = [0] * (2 * len(lbound) + 5)
        stack_j = [0] * (2 * len(lbound) + 5)
        stack_idx = 1
        idx = 0
        stack_i[1] = 0
        stack_j[1] = len(lbound) - 1
        while stack_idx > 0:
            i = stack_i[stack_idx]
            j = stack_j[stack_idx]
            stack_idx -= 1
            included_i[idx] = i
            included_j[idx] = j
            idx += 1
            if i + 1 < j:
                k = j - 1 - np.array(lbound[j - 1 : i : -1]).argmin()
                stack_idx += 1
                stack_i[stack_idx] = k
                stack_j[stack_idx] = j
                stack_idx += 1
                stack_i[stack_idx] = i
                stack_j[stack_idx] = k

        return included_i[:idx], included_j[:idx]

    def decode_tree_by_lbound(self, lbound, h_leftspan, h_rightspan, sentence):
        i_bound, j_bound = self.get_spans_by_lbound(lbound, 0, len(lbound) - 1)
        h_label = h_rightspan[j_bound] - h_leftspan[i_bound]
        label_scores = self.f_label(h_label)
        label_index = torch.argmax(label_scores, dim=1).cpu().numpy().tolist()
        # The root label cannot be the empty label (index 0).
        root_label_index = (
            (torch.argmax(label_scores[:1, 1:], dim=1) + 1).cpu().numpy().tolist()
        )
        label_index[0] = root_label_index[0]

        idx = -1

        def make_tree():
            nonlocal idx
            idx += 1
            i, j, label_idx = i_bound[idx], j_bound[idx], label_index[idx]
            label = self.label_vocab.value(label_idx)
            if (i + 1) >= j:
                tag, word = sentence[i]
                tree = trees_mod.LeafParseNode(int(i), tag, word, 0, 0, (), ())
                if label:
                    tree = trees_mod.InternalParseNode(label, [tree])
                return [tree]
            left_trees = make_tree()
            right_trees = make_tree()
            children = left_trees + right_trees
            if label:
                return [trees_mod.InternalParseNode(label, children)]
            return children

        return make_tree()[0]
