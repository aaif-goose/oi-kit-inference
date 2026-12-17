// Compare in descending FP32 order, then by ascending source position.
// route_key gives the same order to the two signs of zero.
template <typename Scores>
ROUTE_INLINE bool earlier_position(Scores scores, uint a, uint b) {
    uint x = route_key(isnan(scores[a]) ? -INFINITY : scores[a]);
    uint y = route_key(isnan(scores[b]) ? -INFINITY : scores[b]);
    return x < y || (x == y && a < b);
}

// The root is the lowest-ranked winner. Keep only the selected indices
// in the output row, including when the candidate count exceeds one group.
template <typename Scores, typename Ids>
ROUTE_INLINE void sift_positions(Scores scores, Ids ids, uint n, uint i) {
    uint id = ids[i];
    while (i < n / 2) {
        uint child = 2 * i + 1;
        if (child + 1 < n && earlier_position(scores, ids[child], ids[child + 1])) ++child;
        if (!earlier_position(scores, id, ids[child])) break;
        ids[i] = ids[child];
        i = child;
    }
    ids[i] = id;
}

template <typename Scores, typename Ids>
ROUTE_INLINE void top_positions(Scores scores, Ids ids, uint width, uint count) {
    for (uint i = 0; i < count; ++i) ids[i] = i;
    for (uint i = count / 2; i > 0; --i) sift_positions(scores, ids, count, i - 1);
    for (uint i = count; i < width; ++i) {
        if (earlier_position(scores, i, ids[0])) {
            ids[0] = i;
            sift_positions(scores, ids, count, 0);
        }
    }
    for (uint i = count; i > 1; --i) {
        route_swap(ids, 0, i - 1);
        sift_positions(scores, ids, i - 1, 0);
    }
}
