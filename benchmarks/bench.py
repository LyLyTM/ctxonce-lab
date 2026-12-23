"""Benchmark tables for ctxonce-lab.  Run: python3 -m benchmarks.bench"""
import random
from fractions import Fraction

from ctxonce.core import (
    distinct_labels, insert_bases, make_cohort, make_stack, max_abs_diff,
    mutate, predict_distinct_from_variants, random_sequence,
    receptive_span, reference_reuse, reverse_complement, split_costs,
    whole_window_dedup, work_units,
)

GEO = [(5, 1, 8), (5, 2, 8), (3, 4, 8)]


def stack(seed=1, geo=GEO, alphabet=4):
    return make_stack(random.Random(seed), geo, alphabet)


def fmt(fr):
    return f"{float(fr):.2f}"


def table1_exactness_and_work():
    print("== 1. Exactness and work (L=200, 50 haplotypes x 3 SNV) ==")
    ref, cohort, _ = make_cohort(random.Random(42), 200, 50, 3)
    layers = stack()
    diff, stats = max_abs_diff(layers, [ref] + cohort)
    for i, (total, distinct) in enumerate(stats, 1):
        print(f"  layer {i}: total {total} distinct {distinct} "
              f"ratio {fmt(Fraction(total, distinct))}x")
    dense, addressed = work_units(layers, stats)
    print(f"  max |content-addressed - dense| = {diff}")
    print(f"  multiply-adds dense {dense} addressed {addressed} "
          f"({fmt(Fraction(dense, addressed))}x less)")


def table2_cohort_scaling():
    print("== 2. Cohort scaling (L=500, 2 SNV/haplotype, top layer) ==")
    layers = stack()
    for h in (1, 10, 50, 100, 200, 400):
        ref, cohort, _ = make_cohort(random.Random(7), 500, h, 2)
        total, distinct = distinct_labels(layers, [ref] + cohort)[-1]
        print(f"  H={h:4d} total {total:7d} distinct {distinct:6d} "
              f"ratio {fmt(Fraction(total, distinct))}x "
              f"distinct/hap {fmt(Fraction(distinct, h + 1))}")


def table3_sharing_geometry():
    print("== 3. What sharing depends on (L=500, top layer distinct) ==")
    layers = stack()
    ref, priv, _ = make_cohort(random.Random(7), 500, 100, 2)
    _, shared, _ = make_cohort(random.Random(7), 500, 100, 2,
                               shared_positions=(100, 300))
    print(f"  100 hap, private SNV positions : "
          f"{distinct_labels(layers, [ref] + priv)[-1][1]}")
    print(f"  100 hap, same 2 positions      : "
          f"{distinct_labels(layers, [ref] + shared)[-1][1]}")
    print(f"  100 copies of one haplotype    : "
          f"{distinct_labels(layers, [ref] + [priv[0]] * 100)[-1][1]}")
    clustered, _ = mutate(random.Random(3), ref, 10,
                          positions=tuple(range(250, 260)))
    spread, _ = mutate(random.Random(3), ref, 10,
                       positions=tuple(range(50, 500, 45)))
    print(f"  1 hap, 10 clustered SNVs       : "
          f"{distinct_labels(layers, [ref, clustered])[-1][1]}")
    print(f"  1 hap, 10 spread SNVs          : "
          f"{distinct_labels(layers, [ref, spread])[-1][1]}")
    ins = insert_bases(ref, 100, (1, 2, 3))
    snv, _ = mutate(random.Random(3), ref, 3, positions=(100, 101, 102))
    print(f"  1 hap, 3-base insertion        : "
          f"{distinct_labels(layers, [ref, ins])[-1][1]}")
    print(f"  1 hap, 3 SNVs same place       : "
          f"{distinct_labels(layers, [ref, snv])[-1][1]}")
    print(f"  reference + reverse complement : "
          f"{distinct_labels(layers, [ref, reverse_complement(ref)])[-1][1]}"
          f" (total 960, no sharing)")


def table4_architecture():
    print("== 4. Cost of one SNV by architecture (L=500, 1 SNV) ==")
    ref, _, _ = make_cohort(random.Random(7), 500, 1, 0)
    seq, _ = mutate(random.Random(3), ref, 1, positions=(250,))
    for geo in [[(5, 1, 8)], [(5, 1, 8)] * 3, GEO,
                [(5, 1, 8), (5, 2, 8), (5, 4, 8), (5, 8, 8)],
                [(11, 1, 8)], [(3, 1, 8)] * 6]:
        layers = stack(1, geo)
        stats = distinct_labels(layers, [ref, seq])
        base = 500 - receptive_span(layers)
        print(f"  {str(geo):52s} span {receptive_span(layers):3d} "
              f"new top labels {stats[-1][1] - base}")


def table5_baselines():
    print("== 5. Window baselines vs content-addressed (W=64) ==")
    ref, cohort, _ = make_cohort(random.Random(42), 200, 50, 3)
    total_w, distinct_w = whole_window_dedup([ref] + cohort, 64)
    total_r, compute_r = reference_reuse(cohort, ref, 64)
    print(f"  whole-window dedup : {distinct_w}/{total_w} windows "
          f"({fmt(Fraction(total_w, distinct_w))}x)")
    print(f"  reuse vs reference : {compute_r}/{total_r} windows "
          f"({fmt(Fraction(total_r, compute_r))}x)")
    layers = stack()
    _, stats = max_abs_diff(layers, [ref] + cohort)
    dense, addressed = work_units(layers, stats)
    print(f"  content-addressed  : work ratio "
          f"{fmt(Fraction(dense, addressed))}x (all layers)")


def table6_prediction():
    print("== 6. Predicting plan size from variant positions only ==")
    layers = stack()
    ref, cohort, variants = make_cohort(random.Random(42), 200, 50, 3)
    pred = predict_distinct_from_variants(200, variants, layers)
    act = [s[1] for s in distinct_labels(layers, [ref] + cohort)]
    print(f"  random reference   predicted {pred} actual {act}")
    refp = tuple(i % 2 for i in range(200))
    rng = random.Random(5)
    cohort, variants = [], []
    for _ in range(20):
        seq, pos = mutate(rng, refp, 2)
        cohort.append(seq)
        variants.append(pos)
    pred = predict_distinct_from_variants(200, variants, layers)
    act = [s[1] for s in distinct_labels(layers, [refp] + cohort)]
    print(f"  periodic reference predicted {pred} actual {act}")


def table7_split():
    print("== 7. Split-by-tap vs unsplit cost per layer ==")
    layers = stack()
    ref, cohort, _ = make_cohort(random.Random(7), 500, 100, 2)
    print("  related cohort (100 hap x 2 SNV):")
    for i, (u, s) in enumerate(split_costs(layers, [ref] + cohort), 1):
        print(f"    layer {i}: unsplit {u} split {s} "
              f"({fmt(u / s)}x)")
    rng = random.Random(9)
    unrelated = [random_sequence(rng, 500) for _ in range(20)]
    print("  unrelated sequences (20):")
    for i, (u, s) in enumerate(split_costs(layers, unrelated), 1):
        print(f"    layer {i}: unsplit {u} split {s} "
              f"({fmt(u / s)}x)")


def table8_saturation():
    print("== 8. Label-space saturation by layer (L=500, 5 SNV/hap) ==")
    layers = stack()
    for h in (10, 50, 100, 200, 400):
        ref, cohort, _ = make_cohort(random.Random(7), 500, h, 5)
        stats = distinct_labels(layers, [ref] + cohort)
        cells = "  ".join(f"L{i + 1} {d}/{t}"
                           for i, (t, d) in enumerate(stats))
        print(f"  H={h:4d} {cells}   (layer-1 cap 4^5=1024)")


if __name__ == "__main__":
    table1_exactness_and_work()
    table2_cohort_scaling()
    table3_sharing_geometry()
    table4_architecture()
    table5_baselines()
    table6_prediction()
    table7_split()
    table8_saturation()
