"""Exact fold-local Tanimoto KPCA for the audited Morgan-2 bit vectors."""

import numpy as np


MORGAN_BITS = 2048


def _bit_matrix(fingerprints):
    bits = np.asarray(fingerprints)
    if bits.ndim != 2 or bits.shape[1] != MORGAN_BITS:
        raise ValueError(f"fingerprints must have shape (molecules, {MORGAN_BITS})")
    if bits.dtype.kind not in "buif" or not np.all((bits == 0) | (bits == 1)):
        raise ValueError("fingerprints must contain only binary indicators")
    return bits


def morgan_fingerprints(on_bits):
    """Expand the B001 identity registry's chiral radius-2 on-bit lists."""
    rows = list(on_bits)
    result = np.zeros((len(rows), MORGAN_BITS), dtype=np.uint8)
    for index, values in enumerate(rows):
        if values is None:
            raise ValueError(f"missing Morgan fingerprint at row {index}")
        indices = np.asarray(values)
        if (indices.ndim != 1 or (indices.size and
                (indices.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= MORGAN_BITS)))):
            raise ValueError(f"invalid Morgan bit indices at row {index}")
        result[index, indices.astype(np.intp)] = 1
    return result


def _tanimoto(left, right):
    a, b = left.astype(np.float64, copy=False), right.astype(np.float64, copy=False)
    overlap = a @ b.T
    union = a.sum(axis=1)[:, None] + b.sum(axis=1)[None, :] - overlap
    return np.divide(overlap, union, out=np.zeros_like(overlap), where=union != 0)


def tanimoto_kernel(left, right=None):
    """Return the bit-set intersection-to-union ratio, using zero for empty unions."""
    left = _bit_matrix(left)
    return _tanimoto(left, left if right is None else _bit_matrix(right))


class TanimotoKPCA:
    """Fit on unique train-side molecular identities; project queries out of sample."""

    def __init__(self, n_components=128, eigen_tol=1e-12):
        if (isinstance(n_components, bool) or not isinstance(n_components, (int, np.integer))
                or n_components < 1):
            raise ValueError("n_components must be a positive integer")
        if not np.isfinite(eigen_tol) or eigen_tol < 0:
            raise ValueError("eigen_tol must be finite and nonnegative")
        self.n_components = int(n_components)
        self.eigen_tol = float(eigen_tol)

    def fit(self, molecule_keys, fingerprints):
        """Require one fingerprint per distinct molecular key and exclude blind keys upstream."""
        keys = tuple(molecule_keys)
        bits = _bit_matrix(fingerprints)
        if len(keys) != len(bits) or not keys:
            raise ValueError("fit requires at least one key and one fingerprint per key")
        if any(not isinstance(key, str) or not key.strip() for key in keys):
            raise ValueError("molecule keys must be nonempty strings")
        if len(set(keys)) != len(keys):
            raise ValueError("fit keys must be unique molecular identities")

        order = sorted(range(len(keys)), key=keys.__getitem__)
        fitted_keys = tuple(keys[i] for i in order)
        train = bits[order].astype(np.uint8, copy=False)
        kernel = _tanimoto(train, train)
        mean = kernel.mean(axis=0)
        grand_mean = float(mean.mean())
        centered = kernel - mean - mean[:, None] + grand_mean
        # Explicit symmetrization keeps the eigensolver independent of rounding order.
        eigenvalues, eigenvectors = np.linalg.eigh((centered + centered.T) * 0.5)
        threshold = max(self.eigen_tol, np.finfo(np.float64).eps * len(keys)) * max(
            1.0, float(np.abs(eigenvalues).max())
        )
        if eigenvalues[0] < -threshold:
            raise ValueError("centered Tanimoto kernel has a material negative eigenvalue")
        positive = np.flatnonzero(eigenvalues > threshold)[::-1]
        selected = positive[:self.n_components]
        eigenvalues = eigenvalues[selected]
        eigenvectors = eigenvectors[:, selected]
        if len(selected):
            pivots = np.abs(eigenvectors).argmax(axis=0)
            eigenvectors *= np.sign(eigenvectors[pivots, np.arange(len(selected))])
        projection = eigenvectors / np.sqrt(eigenvalues)

        for array in (train, mean, eigenvalues, eigenvectors, projection):
            array.setflags(write=False)
        self.fit_keys_ = fitted_keys
        self.train_fingerprints_ = train
        self.train_kernel_mean_ = mean
        self.train_kernel_grand_mean_ = grand_mean
        self.eigenvalues_ = eigenvalues
        self.eigenvectors_ = eigenvectors
        self.projection_ = projection
        self.kernel_rank_ = len(positive)
        self.effective_rank_ = len(selected)
        self.n_features_out_ = self.n_components
        self.eigenvalue_threshold_ = threshold
        return self

    def _check_fitted(self):
        if not hasattr(self, "fit_keys_"):
            raise ValueError("TanimotoKPCA must be fitted before use")

    def transform(self, fingerprints):
        """Return a fixed-width float64 matrix, padding absent axes with zeros."""
        self._check_fitted()
        queries = _bit_matrix(fingerprints)
        embedding = np.zeros((len(queries), self.n_features_out_), dtype=np.float64)
        if self.effective_rank_:
            kernel = _tanimoto(queries, self.train_fingerprints_)
            centered = (kernel - kernel.mean(axis=1, keepdims=True)
                        - self.train_kernel_mean_ + self.train_kernel_grand_mean_)
            embedding[:, :self.effective_rank_] = centered @ self.projection_
        return embedding

    def state_dict(self):
        """Expose a snapshot with sufficient training-only inputs to replay the basis."""
        self._check_fitted()
        return {
            "n_components": self.n_features_out_,
            "eigen_tol": self.eigen_tol,
            "eigenvalue_threshold": self.eigenvalue_threshold_,
            "fit_keys": self.fit_keys_,
            "train_fingerprints": self.train_fingerprints_.copy(),
            "train_kernel_mean": self.train_kernel_mean_.copy(),
            "train_kernel_grand_mean": self.train_kernel_grand_mean_,
            "eigenvalues": self.eigenvalues_.copy(),
            "eigenvectors": self.eigenvectors_.copy(),
            "projection": self.projection_.copy(),
            "kernel_rank": self.kernel_rank_,
            "effective_rank": self.effective_rank_,
        }
