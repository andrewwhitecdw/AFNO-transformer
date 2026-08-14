import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

# Make the package importable from the repo root.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "classification"))

ARGS = SimpleNamespace(
    mixing_type=None,
    fno_blocks=8,
    double_skip=False,
    fno_bias=False,
    fno_softshrink=0.0,
    checkpoint_activations=False,
)

with patch("main_afnonet.get_args", return_value=ARGS):
    from classification.afnonet import Block

import unittest


class TestBlockDimensions(unittest.TestCase):
    def _make_block(self, mixing_type, dim=512, h=10, w=6):
        ARGS.mixing_type = mixing_type
        return Block(dim=dim, h=h, w=w)

    def test_afno_uses_dim(self):
        blk = self._make_block("afno")
        self.assertEqual(blk.filter.hidden_size, 512)

    def test_bfno_uses_dim(self):
        blk = self._make_block("bfno")
        self.assertEqual(blk.filter.hidden_size, 512)

    def test_sa_uses_dim_and_spatial(self):
        blk = self._make_block("sa")
        self.assertEqual(blk.filter.dim, 512)
        self.assertEqual(blk.filter.h, 10)
        self.assertEqual(blk.filter.w, 6)

    def test_gfn_uses_dim_and_spatial(self):
        blk = self._make_block("gfn")
        self.assertEqual(blk.filter.dim, 512)
        self.assertEqual(blk.filter.h, 10)
        self.assertEqual(blk.filter.w, 6)

    def test_ls_uses_dim(self):
        blk = self._make_block("ls")
        self.assertEqual(blk.filter.dim, 512)

    def test_unsupported_mixing_type_raises(self):
        with self.assertRaises(NotImplementedError):
            self._make_block("unsupported")

