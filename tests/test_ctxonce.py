import random
import unittest
from fractions import Fraction

from ctxonce.core import (
    child_label_tuples, content_addressed, dense_activations,
    distinct_labels, insert_bases, layer_lengths, make_cohort, make_stack,
    max_abs_diff, mutate, predict_distinct_from_variants, random_sequence,
    receptive_field_content, receptive_span, reference_reuse,
    reverse_complement, split_costs, whole_window_dedup, work_units,
)

GEO = [(5, 1, 8), (5, 2, 8), (3, 4, 8)]


def stack(seed=1, geo=GEO, alphabet=4):
    return make_stack(random.Random(seed), geo, alphabet)


class TestExactness(unittest.TestCase):
    def test_exact_vs_dense_random_cohort(self):
        ref, cohort, _ = make_cohort(random.Random(42), 200, 50, 3)
        diff, stats = max_abs_diff(stack(), [ref] + cohort)
        self.assertEqual(diff, Fraction(0))
        self.assertEqual(stats, [(9996, 576), (9588, 1788), (9180, 2542)])

    def test_exact_other_geometries(self):
        for geo in [[(3, 1, 4)], [(7, 1, 4), (3, 3, 4), (3, 9, 4)],
                    [(3, 1, 4)] * 5, [(11, 2, 6), (5, 1, 6)]]:
            ref, cohort, _ = make_cohort(random.Random(3), 160, 20, 5)
            diff, _ = max_abs_diff(stack(2, geo), [ref] + cohort)
            self.assertEqual(diff, Fraction(0), geo)

    def test_exact_unrelated_sequences(self):
        rng = random.Random(9)
        cohort = [random_sequence(rng, 200) for _ in range(10)]
        diff, _ = max_abs_diff(stack(), cohort)
        self.assertEqual(diff, Fraction(0))

    def test_label_iff_same_receptive_content(self):
        # Recursive label equality == literal receptive-field content
        # equality, for every pair of positions in a small cohort.
        layers = stack()
        ref, cohort, _ = make_cohort(random.Random(4), 60, 4, 2)
        seqs = [ref] + cohort
        labels = [child_label_tuples(layers, s) for s in seqs]
        for li in range(len(layers)):
            seen = {}
            for h, seq in enumerate(seqs):
                for p, label in enumerate(labels[h][li + 1]):
                    content = receptive_field_content(layers, seq, li + 1, p)
                    if label in seen:
                        self.assertEqual(seen[label], content)
                    else:
                        seen[label] = content
            contents = {}
            for h, seq in enumerate(seqs):
                for p, label in enumerate(labels[h][li + 1]):
                    content = receptive_field_content(layers, seq, li + 1, p)
                    if content in contents:
                        self.assertEqual(contents[content], label)
                    else:
                        contents[content] = label

    def test_same_label_same_value_any_weights(self):
        # Two positions sharing a label get identical vectors even after
        # re-randomising every weight: sharing is a property of content.
        ref, cohort, _ = make_cohort(random.Random(4), 80, 6, 2)
        seqs = [ref] + cohort
        for seed in (1, 2, 3):
            values, _ = content_addressed(stack(seed), seqs)
            labels = [child_label_tuples(stack(seed), s) for s in seqs]
            for li in range(3):
                by_label = {}
                for h in range(len(seqs)):
                    for p, label in enumerate(labels[h][li + 1]):
                        vec = values[h][li + 1][p]
                        if label in by_label:
                            self.assertEqual(by_label[label], vec)
                        else:
                            by_label[label] = vec


class TestSharingGeometry(unittest.TestCase):
    def test_single_snv_adds_span_plus_one(self):
        ref, _, _ = make_cohort(random.Random(7), 500, 1, 0)
        for geo in [[(5, 1, 8)] * 3, [(5, 1, 8), (5, 2, 8), (5, 4, 8),
                                        (5, 8, 8)], [(11, 1, 8)],
                    [(3, 1, 8)] * 6]:
            layers = stack(1, geo)
            seq, _ = mutate(random.Random(3), ref, 1, positions=(250,))
            stats = distinct_labels(layers, [ref, seq])
            base = 500 - receptive_span(layers)
            self.assertEqual(stats[-1][1] - base,
                             receptive_span(layers) + 1, geo)

    def test_shallow_layer_label_space_saturates(self):
        # Layer-1 labels are 5-mers: at most 4**5 = 1024 distinct, no
        # matter how large the cohort.
        ref, cohort, _ = make_cohort(random.Random(7), 500, 400, 5)
        stats = distinct_labels(stack(), [ref] + cohort)
        self.assertLessEqual(stats[0][1], 4 ** 5)
        self.assertGreater(stats[2][1], stats[0][1])

    def test_identical_haplotypes_free(self):
        ref, cohort, _ = make_cohort(random.Random(7), 500, 100, 2)
        one = distinct_labels(stack(), [ref, cohort[0]])
        many = distinct_labels(stack(), [ref] + [cohort[0]] * 100)
        self.assertEqual([s[1] for s in one], [s[1] for s in many])
        self.assertEqual(many[-1], (48480, 522))

    def test_shared_positions_dedup_across_cohort(self):
        ref, priv, _ = make_cohort(random.Random(7), 500, 100, 2)
        _, shared, _ = make_cohort(random.Random(7), 500, 100, 2,
                                   shared_positions=(100, 300))
        layers = stack()
        self.assertEqual(distinct_labels(layers, [ref] + priv)[-1],
                         (48480, 4235))
        self.assertEqual(distinct_labels(layers, [ref] + shared)[-1],
                         (48480, 606))

    def test_clustered_snvs_cheaper_than_spread(self):
        ref, _, _ = make_cohort(random.Random(7), 500, 1, 0)
        clustered, _ = mutate(random.Random(3), ref, 10,
                              positions=tuple(range(250, 260)))
        spread, _ = mutate(random.Random(3), ref, 10,
                           positions=tuple(range(50, 500, 45)))
        layers = stack()
        c = distinct_labels(layers, [ref, clustered])[-1][1]
        s = distinct_labels(layers, [ref, spread])[-1][1]
        self.assertEqual((c, s), (510, 690))

    def test_indel_does_not_destroy_sharing(self):
        # Content labels are shift-invariant: inserting 3 bases costs
        # about the same as 3 SNVs at the same place, because downstream
        # contexts still match reference contexts at shifted offsets.
        ref, _, _ = make_cohort(random.Random(7), 500, 1, 0)
        ins = insert_bases(ref, 100, (1, 2, 3))
        snv, _ = mutate(random.Random(3), ref, 3,
                        positions=(100, 101, 102))
        layers = stack()
        self.assertEqual(distinct_labels(layers, [ref, ins])[-1][1], 502)
        self.assertEqual(distinct_labels(layers, [ref, snv])[-1][1], 503)
        diff, _ = max_abs_diff(layers, [ref, ins])
        self.assertEqual(diff, Fraction(0))

    def test_reverse_complement_shares_nothing_deep(self):
        ref, _, _ = make_cohort(random.Random(7), 500, 1, 0)
        stats = distinct_labels(stack(), [ref, reverse_complement(ref)])
        self.assertEqual(stats[1][0], stats[1][1])
        self.assertEqual(stats[2][0], stats[2][1])
        self.assertLess(stats[0][1], stats[0][0])  # 5-mer collisions only

    def test_unrelated_sequences_no_sharing_deep(self):
        rng = random.Random(9)
        cohort = [random_sequence(rng, 500) for _ in range(20)]
        stats = distinct_labels(stack(), cohort)
        self.assertEqual(stats[1][0], stats[1][1])
        self.assertEqual(stats[2][0], stats[2][1])

    def test_cohort_scaling_ratio_grows(self):
        ratios = []
        for h in (1, 10, 100, 400):
            ref, cohort, _ = make_cohort(random.Random(7), 500, h, 2)
            total, distinct = distinct_labels(stack(), [ref] + cohort)[-1]
            ratios.append(Fraction(total, distinct))
        self.assertEqual(ratios, sorted(ratios))
        self.assertGreater(ratios[-1], 15)


class TestBaselinesAndPrediction(unittest.TestCase):
    def test_window_baselines_worse_than_content_addressed(self):
        ref, cohort, _ = make_cohort(random.Random(42), 200, 50, 3)
        layers = stack()
        _, stats = max_abs_diff(layers, [ref] + cohort)
        dense, addressed = work_units(layers, stats)
        self.assertEqual((dense, addressed), (6430080, 1152384))
        total_w, distinct_w = whole_window_dedup([ref] + cohort, 64)
        self.assertEqual((total_w, distinct_w), (6987, 4643))
        total_r, compute_r = reference_reuse(cohort, ref, 64)
        self.assertEqual((total_r, compute_r), (6987, 4819))
        # window-level saving < 1.6x while layer-level work saving > 5x
        self.assertLess(Fraction(total_w, distinct_w), Fraction(8, 5))
        self.assertGreater(Fraction(dense, addressed), 5)

    def test_predictor_overestimates_shallow_and_periodic(self):
        ref, cohort, variants = make_cohort(random.Random(42), 200, 50, 3)
        layers = stack()
        predicted = predict_distinct_from_variants(200, variants, layers)
        actual = [s[1] for s in distinct_labels(layers, [ref] + cohort)]
        self.assertEqual(predicted, [914, 1921, 2729])
        self.assertEqual(actual, [576, 1788, 2542])
        for p, a in zip(predicted, actual):
            self.assertGreater(p, a)

    def test_predictor_collapses_on_periodic_reference(self):
        refp = tuple(i % 2 for i in range(200))
        rng = random.Random(5)
        cohort, variants = [], []
        for _ in range(20):
            seq, pos = mutate(rng, refp, 2)
            cohort.append(seq)
            variants.append(pos)
        layers = stack()
        actual = [s[1] for s in distinct_labels(layers, [refp] + cohort)]
        predicted = predict_distinct_from_variants(200, variants, layers)
        self.assertEqual(actual, [33, 95, 167])
        self.assertEqual(predicted, [383, 627, 830])

    def test_split_wins_when_children_shared_loses_when_not(self):
        ref, cohort, _ = make_cohort(random.Random(7), 500, 100, 2)
        for unsplit, split in split_costs(stack(), [ref] + cohort):
            self.assertLess(split, unsplit)
        rng = random.Random(9)
        unrelated = [random_sequence(rng, 500) for _ in range(20)]
        costs = split_costs(stack(), unrelated)
        # top layer: every child label distinct -> accumulation makes
        # split strictly worse; first layer still wins (4 symbols).
        self.assertGreater(costs[2][1], costs[2][0])
        self.assertLess(costs[0][1], costs[0][0])

    def test_binary_census_periodic(self):
        refb = tuple([0, 1] * 8)
        layers = make_stack(random.Random(1), [(3, 1, 4), (3, 2, 4)],
                            alphabet=2)
        mutants = []
        for p in range(16):
            seq = list(refb)
            seq[p] = 1 - seq[p]
            mutants.append(tuple(seq))
        self.assertEqual(layer_lengths(layers, 16), [16, 14, 10])
        self.assertEqual(distinct_labels(layers, [refb] + mutants),
                         [(238, 8), (170, 16)])
        diff, _ = max_abs_diff(layers, [refb] + mutants, alphabet=2)
        self.assertEqual(diff, Fraction(0))

    def test_dense_oracle_shapes(self):
        layers = stack()
        acts = dense_activations(layers, random_sequence(random.Random(0),
                                                         200))
        self.assertEqual([len(a) for a in acts], [200, 196, 188, 180])
        self.assertEqual([len(a[0]) for a in acts], [4, 8, 8, 8])


if __name__ == "__main__":
    unittest.main()
