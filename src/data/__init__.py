"""Everything that turns a corpus on disk into a training sample.

`loaders` is the live path (one dataset class per corpus, plus the factory);
`preprocess` is offline (corpus -> URDF conversion); `precomputed` is the
pose-invariant cache both sides agree on.
"""
