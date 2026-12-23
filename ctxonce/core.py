"""Content-addressed convolution over a cohort of near-identical sequences.

Lab model (self-defined, exact): a cohort is a list of sequences over a
small alphabet.  A convolutional stack has layers with kernel size,
dilation and channel counts; weights and biases are Fractions and the
nonlinearity is ReLU, so every activation is an exact Fraction vector.

Dense evaluation computes every activation of every sequence.  The
content-addressed scheme labels each activation by the exact input
content inside its receptive field (equivalently, recursively, by the
tuple of child labels) and evaluates each distinct label once per layer,
gathering child values by label.  Because the label determines the whole
computation subtree, the result is *identical* to dense evaluation --
this module proves that by direct comparison and measures how much work
the labelling actually saves under different cohort geometries.

Inspired by "Computing Each Sequence Context Once: Content-Addressed
Convolution for Cohort-Scale Genomic Sequence Models" (Yang et al.,
arXiv:2612.37554).  Only the abstract was read; the labelling rule,
cost model and baselines below are the lab's own explicit definitions,
not a reproduction of the authors' system or numbers.
"""

from fractions import Fraction
import random

ZERO = Fraction(0)


# ---------------------------------------------------------------- cohort

def random_sequence(rng, length, alphabet=4):
    return tuple(rng.randrange(alphabet) for _ in range(length))


def mutate(rng, ref, n_snv, alphabet=4, positions=None):
    """Return (sequence, sorted variant positions) with n_snv SNVs."""
    seq = list(ref)
    if positions is None:
        positions = sorted(rng.sample(range(len(ref)), n_snv))
    for p in positions:
        choices = [a for a in range(alphabet) if a != seq[p]]
        seq[p] = rng.choice(choices)
    return tuple(seq), tuple(positions)


def make_cohort(rng, length, n_hap, snv_per_hap, alphabet=4,
                shared_positions=None):
    """Reference plus n_hap mutated copies.  Returns (ref, cohort, variants).

    If shared_positions is given, every haplotype mutates exactly those
    positions (to independently chosen alleles); otherwise each haplotype
    draws its own positions.
    """
    ref = random_sequence(rng, length, alphabet)
    cohort, variants = [], []
    for _ in range(n_hap):
        seq, pos = mutate(rng, ref, snv_per_hap, alphabet,
                          positions=shared_positions)
        cohort.append(seq)
        variants.append(pos)
    return ref, cohort, variants


# ------------------------------------------------------------------- net

class Layer:
    """One conv layer: kernel k, dilation d, cin -> cout, Fraction weights.

    Output position p reads input positions p + t*d for t in [0, k).
    Valid (unpadded) convolution: out_len = in_len - (k-1)*d.
    """

    def __init__(self, rng, kernel, dilation, cin, cout, weight_den=8):
        self.kernel = kernel
        self.dilation = dilation
        self.cin = cin
        self.cout = cout
        self.span = (kernel - 1) * dilation
        self.weights = [
            [[Fraction(rng.randint(-weight_den, weight_den), weight_den)
              for _ in range(cin)] for _ in range(kernel)]
            for _ in range(cout)
        ]
        self.bias = [Fraction(rng.randint(-weight_den, weight_den),
                              weight_den) for _ in range(cout)]

    def out_len(self, in_len):
        n = in_len - self.span
        if n <= 0:
            raise ValueError("sequence shorter than receptive span")
        return n

    def apply(self, children):
        """children: list of k input vectors (each length cin) -> cout vec."""
        out = []
        for o in range(self.cout):
            acc = self.bias[o]
            w = self.weights[o]
            for t in range(self.kernel):
                wt, child = w[t], children[t]
                for c in range(self.cin):
                    if wt[c] and child[c]:
                        acc += wt[c] * child[c]
            out.append(acc if acc > 0 else ZERO)  # ReLU
        return tuple(out)


def make_stack(rng, geometry, alphabet=4):
    """geometry: list of (kernel, dilation, cout).  Input is one-hot."""
    layers, cin = [], alphabet
    for kernel, dilation, cout in geometry:
        layers.append(Layer(rng, kernel, dilation, cin, cout))
        cin = cout
    return layers


def receptive_span(layers):
    """Total input span covered by one top-layer activation."""
    return sum(layer.span for layer in layers)


def layer_lengths(layers, length):
    lens = [length]
    for layer in layers:
        lens.append(layer.out_len(lens[-1]))
    return lens


def one_hot(symbol, alphabet=4):
    return tuple(Fraction(1) if i == symbol else ZERO
                 for i in range(alphabet))


# ------------------------------------------------------------- dense oracle

def dense_activations(layers, seq, alphabet=4):
    """All activations of one sequence: list per layer of position vectors.

    Layer 0 in the returned list is the one-hot input.
    """
    acts = [[one_hot(s, alphabet) for s in seq]]
    for layer in layers:
        prev = acts[-1]
        cur = []
        for p in range(layer.out_len(len(prev))):
            children = [prev[p + t * layer.dilation]
                        for t in range(layer.kernel)]
            cur.append(layer.apply(children))
        acts.append(cur)
    return acts


# ------------------------------------------------- content-addressed scheme

def input_labels(seq):
    """Layer-0 label of a position is its symbol."""
    return list(seq)


def child_label_tuples(layers, seq):
    """Per layer, the recursive label of every position.

    Label at layer l+1 position p is the tuple of labels of the child
    positions it reads.  Two activations share a label iff the input
    content of their receptive fields is identical (induction on layers),
    which is exactly the condition for their values to coincide for
    *every* choice of weights.
    """
    labels = [input_labels(seq)]
    for layer in layers:
        prev = labels[-1]
        cur = []
        for p in range(layer.out_len(len(prev))):
            cur.append(tuple(prev[p + t * layer.dilation]
                             for t in range(layer.kernel)))
        labels.append(cur)
    return labels


def receptive_field_content(layers, seq, layer_idx, pos):
    """The literal input substring feeding one activation (oracle label)."""
    lo, hi = pos, pos
    for layer in reversed(layers[:layer_idx]):
        hi = hi + layer.span
    return seq[lo:hi + 1]


def content_addressed(layers, cohort, alphabet=4):
    """Evaluate each distinct label once per layer across the whole cohort.

    Returns (values, stats): values[h][l] is the list of activation
    vectors of haplotype h at layer l (layer 0 = one-hot input);
    stats[l] = (total_activations, distinct_labels) for layer l >= 1.
    """
    all_labels = [child_label_tuples(layers, seq) for seq in cohort]
    # value cache per layer: label -> vector
    caches = [dict() for _ in layers]
    values = []
    stats = [[0, 0] for _ in layers]
    for h, seq in enumerate(cohort):
        per_layer = [[one_hot(s, alphabet) for s in seq]]
        for li, layer in enumerate(layers):
            cache = caches[li]
            cur = []
            for p, label in enumerate(all_labels[h][li + 1]):
                stats[li][0] += 1
                vec = cache.get(label)
                if vec is None:
                    if li == 0:
                        children = [one_hot(s, alphabet) for s in label]
                    else:
                        child_cache = caches[li - 1]
                        children = [child_cache[c] for c in label]
                    vec = layer.apply(children)
                    cache[label] = vec
                    stats[li][1] += 1
                cur.append(vec)
            per_layer.append(cur)
        values.append(per_layer)
    return values, [tuple(s) for s in stats]


def max_abs_diff(layers, cohort, alphabet=4):
    """Exactness check: content-addressed vs dense oracle, max |diff|."""
    values, stats = content_addressed(layers, cohort, alphabet)
    worst = ZERO
    for h, seq in enumerate(cohort):
        dense = dense_activations(layers, seq, alphabet)
        for li in range(len(layers) + 1):
            for a, b in zip(values[h][li], dense[li]):
                for x, y in zip(a, b):
                    d = abs(x - y)
                    if d > worst:
                        worst = d
    return worst, stats


# ---------------------------------------------------------------- baselines

def whole_window_dedup(cohort, window):
    """Distinct length-`window` windows vs total windows over the cohort.

    This is the whole-window deduplication baseline: a window is reused
    only if the entire window matches, so one SNV invalidates every
    window covering it at full window width.
    """
    seen, total = set(), 0
    for seq in cohort:
        for p in range(len(seq) - window + 1):
            total += 1
            seen.add(seq[p:p + window])
    return total, len(seen)


def reference_reuse(cohort, ref, window):
    """Idealised per-window reuse against the reference.

    A haplotype window is 'free' if it equals the reference window at the
    same offset; otherwise it must be computed.  Returns
    (total_windows, windows_to_compute) including the reference itself
    computed once.
    """
    total, compute = 0, 0
    ref_windows = [ref[p:p + window]
                   for p in range(len(ref) - window + 1)]
    total += len(ref_windows)
    compute += len(set(ref_windows))
    for seq in cohort:
        for p in range(len(seq) - window + 1):
            total += 1
            if seq[p:p + window] != ref_windows[p]:
                compute += 1
    return total, compute


def distinct_labels(layers, cohort):
    """Per layer (total, distinct) without evaluating any weights."""
    stats = []
    seen = [set() for _ in layers]
    totals = [0] * len(layers)
    for seq in cohort:
        labels = child_label_tuples(layers, seq)
        for li in range(len(layers)):
            totals[li] += len(labels[li + 1])
            seen[li].update(labels[li + 1])
    return [(totals[li], len(seen[li])) for li in range(len(layers))]


def work_units(layers, stats):
    """Multiply-add units: dense vs content-addressed, summed over layers.

    One activation evaluation costs kernel*cin*cout multiply-adds.
    """
    dense = addressed = 0
    for layer, (total, distinct) in zip(layers, stats):
        unit = layer.kernel * layer.cin * layer.cout
        dense += total * unit
        addressed += distinct * unit
    return dense, addressed


# ------------------------------------------------------------- plan prediction

def predict_distinct_from_variants(ref_len, variants, layers):
    """Predict distinct labels per layer from variant positions only.

    Lab's predictor: assume every reference context is distinct and every
    variant-bearing context is new and unique.  Then distinct labels at
    layer l = (reference positions) + sum over haplotypes of positions
    whose receptive field contains at least one of its variants, with
    identical (position-set) haplotypes counted once.  Periodic or
    low-complexity references break the first assumption; shared alleles
    break the second.
    """
    lens = layer_lengths(layers, ref_len)
    # receptive span of layer l (1-based) in input coordinates
    spans, acc = [], 0
    for layer in layers:
        acc += layer.span
        spans.append(acc)
    unique_haps = {tuple(v) for v in variants}
    predicted = []
    for li in range(len(layers)):
        extra = 0
        for pos_set in unique_haps:
            affected = set()
            for v in pos_set:
                for p in range(max(0, v - spans[li]),
                               min(lens[li + 1], v + 1)):
                    affected.add(p)
            extra += len(affected)
        predicted.append(lens[li + 1] + extra)
    return predicted


# ------------------------------------------------------------ split-by-tap

def split_costs(layers, cohort, gather_overhead=Fraction(1, 4)):
    """Per layer, cost of evaluating distinct labels two ways.

    Unsplit: each distinct label is one gather + matrix product over all
    taps:  D * (k*cin*cout + overhead*k*cin).
    Split by tap: for each tap t, only the distinct child labels that
    actually feed tap t are multiplied by W_t, then the k partial sums
    are accumulated per distinct parent label:
    sum_t D_t * (cin*cout + overhead*cin) + D*k*cout, where D_t counts
    distinct child labels in tap position t among distinct parent
    labels.  Split wins exactly when child labels are much fewer than
    parent labels; when D_t = D for every tap the accumulation term
    makes split strictly worse.
    Costs are in multiply-add units; overhead is charged per gathered
    input element.  Returns list of (unsplit, split) Fractions.
    """
    seen = [set() for _ in layers]
    for seq in cohort:
        labels = child_label_tuples(layers, seq)
        for li in range(len(layers)):
            seen[li].update(labels[li + 1])
    out = []
    for li, layer in enumerate(layers):
        labels = seen[li]
        unit = layer.cin * layer.cout
        unsplit = len(labels) * (layer.kernel * unit
                                 + gather_overhead * layer.kernel
                                 * layer.cin)
        split = Fraction(len(labels) * layer.kernel * layer.cout)
        for t in range(layer.kernel):
            child_set = {label[t] for label in labels}
            split += len(child_set) * (unit
                                       + gather_overhead * layer.cin)
        out.append((Fraction(unsplit), split))
    return out


# ------------------------------------------------------------ cohort surgery

def insert_bases(seq, pos, inserted):
    return seq[:pos] + tuple(inserted) + seq[pos:]


def reverse_complement(seq, alphabet=4):
    return tuple(alphabet - 1 - s for s in reversed(seq))
