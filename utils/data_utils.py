import itertools

import numpy as np
import torch


def cnn_tokenizer(seq, max_len=6000):
    nucl = dict(
        enumerate(
            ["A", "C", "G", "T","N"]
        )
    )
    seq_len = len(seq)
    if seq_len > max_len:
        trim_len = max_len // 2
        seq = seq[:trim_len] + seq[-trim_len:]

    nucl = {v: k for k, v in nucl.items()}
    seq_enc = torch.zeros((max_len, len(nucl)))
    for i in range(len(seq)):
        seq_enc[i] = mk_code(nucl[seq[i]], len(nucl))

    return seq_enc


def mk_code(s, n_poss=5):
    enc = [0.0] * n_poss
    enc[int(s)] = 1
    return torch.tensor(enc)


def generate_kmers(sequence, k):
    return [sequence[i:i+k] for i in range(len(sequence) - k + 1)]


# Function to encode sequences using k-mer frequency
def kmer_encode(sequences, k, max_len=6000):
    possible_kmers = [''.join(p) for p in itertools.product('ACGT', repeat=k)]
    kmer_vectors = []

    for sequence in sequences:
        kmers = generate_kmers(sequence, k)
        kmer_freq = {kmer: 0 for kmer in possible_kmers}
        for kmer in kmers:
            if kmer in kmer_freq:
                kmer_freq[kmer] += 1
        total_kmers = len(kmers)
        kmer_vector = [count / total_kmers for count in kmer_freq.values()]
        kmer_vectors.append(kmer_vector)

    return np.array(kmer_vectors)


class AttributeDict(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__
