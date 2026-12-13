"""Search spaces (design doc §4.5): the genomes a problem admits."""

from auxein.spaces.box import Box
from auxein.spaces.codec import CanonicalEncodingError, GenomeCodec, StructuredSpace, canonical_json, codec_of
from auxein.spaces.mixed import Binary, BinarySpace, Categorical, Integer, IntegerSpace, MixedSpace, Real
from auxein.spaces.sequence import SequenceCodec, SequenceSpace
from auxein.spaces.space import Space
from auxein.spaces.vector_set import VectorSet, VectorSetCodec, VectorSetSpace

__all__ = [
    "Binary",
    "BinarySpace",
    "Box",
    "CanonicalEncodingError",
    "Categorical",
    "GenomeCodec",
    "Integer",
    "IntegerSpace",
    "MixedSpace",
    "Real",
    "SequenceCodec",
    "SequenceSpace",
    "Space",
    "StructuredSpace",
    "VectorSet",
    "VectorSetCodec",
    "VectorSetSpace",
    "canonical_json",
    "codec_of",
]
