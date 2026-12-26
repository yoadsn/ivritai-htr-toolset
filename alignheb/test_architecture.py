import unittest

import torch

from alignheb.encoder import Encoder
from workbench.viewer import describe_alignheb_architecture


class ArchitectureTests(unittest.TestCase):
    def test_shapes_and_parameter_counts(self):
        model = Encoder().eval()
        for width in (160, 400, 159):
            spec = describe_alignheb_architecture(width)
            nodes = {node["id"]: node for node in spec["nodes"]}
            with torch.no_grad():
                output = model(torch.zeros(1, 1, 32, width))
            self.assertEqual(nodes["ah_collapse"]["out_shape"],
                             f"[B, {output.shape[1]}, {output.shape[2]}]")
            self.assertEqual(sum(node["params"] for node in spec["nodes"]),
                             sum(p.numel() for p in model.parameters()))
            self.assertEqual(nodes["ah_pool"]["in_shape"], "[2B, 40, 64] (training)")
            self.assertTrue(all(edge["from"] in nodes and edge["to"] in nodes for edge in spec["edges"]))
