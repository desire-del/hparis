# SPDX-License-Identifier: LGPL-3.0-or-later
# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the
# Hi ! PARIS Center.
"""Unit tests of HMVAT on synthetic tensors (no data, no download, CPU, a few seconds)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from hparis.hmvat import calibrate as cal
from hparis.hmvat import losses as L
from hparis.hmvat import tokenize as tk
from hparis.hmvat import views
from hparis.hmvat.config import load_config
from hparis.hmvat.model import HMVAT

COLS = ["log_n_words", "comma_density", "en_pronoun_we_density", "nrc_V_mean", "nrc_V_q10",
        "nrc_A_mean", "nrc_A_q90", "nrc_D_mean", "ctx_extreme_positive_fraction",
        "ctx_lexical_emotional_magnitude_mean", "en_positive_frame_density",
        "en_intensifier_density", "exclamation_density", "nrc_hit_count_log",
        "nrc_word_coverage", "glove_mean_00", "glove_mean_01", "glove_mean_02"]


def _meta():
    groups = [views.group_of(c) for c in COLS]
    return {"cols": COLS, "groups": groups, "group_names": sorted(set(groups)),
            "blind": views.blind_columns(COLS), "teacher": views.teacher_columns(COLS),
            "targets": views.decoder_targets(COLS), "family_names": views.FAMILY_NAMES,
            "sources": ["a", "b", "c", "d"],
            "nuisance": ["log_n_words", "nrc_hit_count_log", "nrc_word_coverage"]}


def _batch(B=16, text=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, len(COLS), generator=g)
    x[0, 3] = float("nan")
    b = {"x": x, "src": torch.randint(0, 4, (B,), generator=g),
         "fam": torch.randn(B, 6, generator=g), "rel": torch.rand(B, 2, generator=g),
         "dupw": torch.ones(B), "nuis": torch.randn(B, 3, generator=g)}
    if text:
        n_chunks = [1 + (i % 3) for i in range(B)]
        C = sum(n_chunks)
        tok = torch.randint(4, 50, (C, 9), generator=g)
        tok[:, 0] = tk.CLS
        tok[0, 5:] = tk.PAD
        owner = torch.tensor([i for i, n in enumerate(n_chunks) for _ in range(n)])
        pos = torch.tensor([c for n in n_chunks for c in range(n)])
        cmap = torch.full((B, 3), -1, dtype=torch.long)
        cmap[owner, pos] = torch.arange(C)
        b.update(tok=tok, chunk_owner=owner, chunk_pos=pos,
                 chunk_ntok=(tok.ne(0).sum(1) - 1).float(), chunk_map=cmap)
    return b


def _model(variant="T3", **text):
    cfg = load_config(variant, path=None, overrides=["model.d=32", "model.ff=64",
                                                     "model.feat_layers=1",
                                                     "model.text_layers=1",
                                                     "model.glove_tokens=2"])
    return HMVAT(cfg, _meta(), vocab_size=50 if cfg.text.enabled else 0), cfg


def _perm(model):
    return [COLS.index(c) for c in model.col_order]


def test_teacher_columns_never_reach_the_affect_path():
    blind, teach = set(views.blind_columns(COLS)), set(views.teacher_columns(COLS))
    assert not blind & teach
    assert {"nrc_V_mean", "nrc_D_mean", "ctx_extreme_positive_fraction",
            "en_positive_frame_density", "exclamation_density"} <= teach
    assert {"log_n_words", "glove_mean_00", "nrc_hit_count_log"} <= blind
    model, _ = _model()
    kept = model.blind_keep.tolist()
    names = ["CLS", "SRC", *model.scalar_cols] + ["glove"] * model.feat.n_glove_tokens
    assert not {names[k] for k in kept} & teach


def test_blind_scores_ignore_teacher_values():
    """Changing only teacher columns must not change the affect scores (no leak)."""
    model, _ = _model()
    model.eval()
    b = _batch()
    b["x"] = b["x"][:, _perm(model)]
    s1 = model.forward_affect(b)["s"]
    tpos = [k for k, c in enumerate(model.col_order) if c in set(views.teacher_columns(COLS))]
    b["x"][:, tpos] += 3.0
    assert torch.allclose(s1, model.forward_affect(b)["s"], atol=1e-5)


@pytest.mark.parametrize("pooling", ["mean", "weighted", "attention"])
def test_text_model_forward_backward(pooling):
    model, cfg = _model("T5")
    cfg.model.pooling = pooling
    b = _batch(text=True)
    b["x"] = b["x"][:, _perm(model)]
    o = model.forward_affect(b)
    assert o["s"].shape == (16, 2) and torch.isfinite(o["s"]).all()
    w = o["chunk_weights"]
    assert torch.allclose(w.sum(1), torch.ones(16, 2), atol=1e-5)
    dec = model.decode(o, b)
    loss, _ = L.xview_loss(dec, b["x"], b["fam"], model.target_idx)
    (loss + o["s"].pow(2).mean()).backward()
    assert model.text.tok_emb.weight.grad is not None


def test_weighted_pooling_uses_token_counts():
    model, _ = _model("T4")
    b = _batch(text=True)
    b["x"] = b["x"][:, _perm(model)]
    o = model.forward_affect(b)
    k = 2  # speech with 3 chunks
    n = b["chunk_ntok"][b["chunk_map"][k]]
    assert torch.allclose(o["chunk_weights"][k, :, 0], n / n.sum(), atol=1e-5)


def test_mfm_mask_masks_observed_and_whole_groups():
    x = torch.randn(64, 10)
    x[:, 3] = float("nan")
    gid = torch.tensor([0, 0, 1, 1, 2, 2, 2, 3, 3, 3])
    m, gm = L.mfm_mask(x, gid, 4, 0.3, 1.0, torch.Generator().manual_seed(0))
    assert not m[:, 3].any()
    assert gm.dtype == torch.bool
    rows = ~gm
    full = [(m[r][gid == g] | x[r][gid == g].isnan()).all() for r in range(64) if rows[r]
            for g in range(4)]
    assert any(full)


def test_mask_tokens_protects_specials_and_negations():
    tok = torch.randint(4, 100, (50, 20))
    tok[:, 0] = tk.CLS
    tok[:, -3:] = tk.PAD
    tok[:, 5] = 42
    out, sel = L.mask_tokens(tok, 0.5, 100, protect=torch.tensor([42]), bert=False,
                             gen=torch.Generator().manual_seed(0))
    assert not sel[:, 0].any() and not sel[:, -3:].any() and not sel[:, 5].any()
    assert (out[sel] == tk.MASK).all() and 0.3 < sel[:, 1:5].float().mean() < 0.7


def test_preferences_require_agreement():
    s = torch.tensor([[2.0, 2.0], [0.0, 0.0], [2.0, -2.0], [0.0, 0.0]])
    rel = torch.ones(4, 2)
    i, j, q, c = L.batch_preferences(s, rel, torch.ones(4), torch.zeros(4, dtype=torch.long),
                                     min_conf=0.05)
    pairs = {(int(a), int(b)): (float(qq), float(cc)) for a, b, qq, cc in zip(i, j, q, c)}
    assert pairs[(0, 1)][0] > 0.8 and pairs[(0, 1)][1] > 0.3     # both sources agree
    assert (2, 3) not in pairs or pairs[(2, 3)][1] < pairs[(0, 1)][1] / 3   # sources disagree
    i2, *_ = L.batch_preferences(s, rel, torch.ones(4), torch.tensor([0, 1, 0, 1]))
    assert len(i2) == 0 or all(int(a) % 2 == int(b) % 2 for a, b in zip(i2, i2))


def test_rank_loss_prefers_consistent_order():
    i, j = torch.tensor([0]), torch.tensor([1])
    q, c = torch.tensor([1.0]), torch.tensor([1.0])
    good = L.rank_loss(torch.tensor([2.0, 0.0]), i, j, q, c)
    bad = L.rank_loss(torch.tensor([0.0, 2.0]), i, j, q, c)
    assert good < bad


def test_variance_loss_penalises_collapse():
    z = torch.zeros(32, 8)
    s = torch.zeros(32, 2)
    assert L.variance_loss([z], s) > L.variance_loss([torch.randn(32, 8) * 2],
                                                     torch.randn(32, 2) * 2)


def test_consistency_is_scale_free_above_the_floor():
    s1 = 3 * torch.randn(256, 2)
    assert torch.isclose(L.consistency_loss(s1, s1 + 0.3), L.consistency_loss(10 * s1,
                                                                               10 * s1 + 3))


def test_consistency_gradient_stays_bounded_when_scores_shrink():
    """Regression test of the T5 collapse: no 1 / std^2 blow-up for tiny scores."""
    s1 = (1e-3 * torch.randn(256, 2)).requires_grad_()
    s2 = 1e-3 * torch.randn(256, 2)
    L.consistency_loss(s1, s2).backward()
    assert float(s1.grad.abs().max()) < 1e-3


def test_chunk_spans_cover_everything():
    for n in (0, 1, 127, 128, 129, 700):
        spans = tk.chunk_spans(n, 128)
        assert sum(e - s for s, e in spans) == n and all(e - s <= 128 for s, e in spans)


def test_compact_vocab_reserves_specials():
    raw = np.array([7, 7, 7, 9, 9, 9, 11])
    vocab = tk.build_vocab(raw, min_count=2)
    assert set(vocab.values()) == {4, 5} and min(vocab.values()) == tk.N_SPECIAL
    assert tk.to_compact(np.array([7, 11, 9]), vocab).tolist() == [vocab[7], tk.UNK, vocab[9]]


def test_words_backend_without_external_artefact():
    t = tk.Tokenizer("words")
    ids = t.encode_batch(["Ce n'est pas bien.", "pas bien"])
    assert ids[1] == ids[0][4:6]  # ce n ' est | pas bien | .


def test_calibration_keeps_ranking_and_sets_scale():
    rng = np.random.default_rng(0)
    s = np.c_[rng.standard_t(3, 5000), rng.normal(size=5000)]
    y = cal.calibrate(s, "robust", "team")
    assert abs(y[:, 0].mean() - 0.491) < 1e-9 and abs(y[:, 0].std() - 0.083) < 1e-9
    assert np.corrcoef(np.argsort(np.argsort(s[:, 1])), np.argsort(np.argsort(y[:, 1])))[0, 1] \
        > 0.9999
    h = cal.harmonize([s[:, 1], 100 * s[:, 1] + 5])
    assert np.allclose(h, (s[:, 1] - s[:, 1].mean()) / s[:, 1].std(), atol=1e-6)


def test_config_variants_and_overrides():
    t1 = load_config("T1", path=None)
    assert t1.objectives == ["mfm"] and t1.score == "mfm_impute"
    t5 = load_config("T5", path=None, overrides=["train.batch=32", "loss.rank=0.25"])
    assert t5.text.enabled and "cons" in t5.objectives and "mlm" in t5.objectives
    assert t5.train.batch == 32 and t5.loss.rank == 0.25
    p = load_config("T5", path=None, overrides=["train.init_from=models/hmvat/x/ckpt_xview.pt"])
    assert p.train.init_from == "models/hmvat/x/ckpt_xview.pt"
    assert load_config("T3", path=None).train.device == "cpu"
    with pytest.raises(ValueError):
        load_config("T9", path=None)


def test_text_only_path_is_finite_without_any_feature():
    """EmoBank path: every provided column missing (NaN), every feature token but CLS_F
    dropped -> finite scores that depend on the text only."""
    from hparis.hmvat.infer import _drop_pad

    model, _ = _model("T5")
    model.eval()
    b = _batch(text=True)
    b["x"] = torch.full_like(b["x"], float("nan"))
    pad = _drop_pad(model, 16, "features", "cpu", None)
    assert pad[:, 0].logical_not().all() and pad[:, 1:].all()
    s = model.forward_affect(b, feat_pad=pad)["s"]
    assert torch.isfinite(s).all()
    b["tok"] = torch.where(b["tok"] > 3, (b["tok"] * 7) % 46 + 4, b["tok"])
    assert not torch.allclose(s, model.forward_affect(b, feat_pad=pad)["s"])
