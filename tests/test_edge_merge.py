import unittest

from conceptgraph.slam.slam_classes import (
    MapEdgeMapping,
    compute_merged_index_updates,
)


def make_objects(*object_ids):
    return [{"id": object_id} for object_id in object_ids]


class TestEdgeMerge(unittest.TestCase):
    def test_unmerged_edge_keeps_its_endpoints(self):
        edges = MapEdgeMapping(make_objects("a", "b"))
        edges.add_or_update_edge(0, 1, "left of")

        edges.update_objects_list(make_objects("a", "b"))
        edges.merge_update_indices([0, 1])

        self.assertEqual(list(edges.edges_by_index), [(0, 1)])
        self.assertEqual(list(edges.edges_by_uuid), [("a", "b")])

    def test_edge_endpoint_is_redirected_to_surviving_object(self):
        edges = MapEdgeMapping(make_objects("removed", "target", "other"))
        edges.add_or_update_edge(0, 2, "left of")

        edges.update_objects_list(make_objects("target", "other"))
        edges.merge_update_indices([0, 0, 1])

        self.assertEqual(list(edges.edges_by_index), [(0, 1)])
        self.assertEqual(list(edges.edges_by_uuid), [("target", "other")])

    def test_chained_merges_resolve_to_final_survivor(self):
        updates = compute_merged_index_updates(
            num_objects=4,
            kept_objects=[False, False, True, True],
            merge_operations=[(0, 1), (1, 2)],
        )

        self.assertEqual(updates, [0, 0, 0, 1])

    def test_edge_collapsing_to_self_loop_is_removed(self):
        edges = MapEdgeMapping(make_objects("source", "target"))
        edges.add_or_update_edge(0, 1, "left of")

        edges.update_objects_list(make_objects("target"))
        edges.merge_update_indices([0, 0])

        self.assertEqual(edges.edges_by_index, {})
        self.assertEqual(edges.edges_by_uuid, {})


if __name__ == "__main__":
    unittest.main()
