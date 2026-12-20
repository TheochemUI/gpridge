// Scheme I product of two length-n factors. Slice integers stay exact in
// binary64 and the slice scales stay outside the sum.

SCHEME_I_HD double scheme_i_trunc(double value)
{
#if defined(__CUDA_ARCH__)
    return trunc(value);
#else
    return std::trunc(value);
#endif
}

SCHEME_I_HD int scheme_i_slice_bits(int length)
{
    if (length < 1) length = 1;
    int bits = 0;
    unsigned long long rest = static_cast<unsigned long long>(length);
    while (rest > 1) {
        rest >>= 1;
        ++bits;
    }
    if ((static_cast<unsigned long long>(length) &
         (static_cast<unsigned long long>(length) - 1ULL)) != 0)
        ++bits;
    const int width = (52 - bits) / 2;
    return width < 1 ? 1 : width;
}

SCHEME_I_HD int scheme_i_split(const double* values, int length, int bits,
                               double* slices, int cap)
{
    double max_abs = 0.0;
    for (int i = 0; i < length; ++i) {
        if (!scheme_ii_isfinite(values[i])) return -1;
        const double magnitude = values[i] < 0.0 ? -values[i] : values[i];
        if (magnitude > max_abs) max_abs = magnitude;
    }
    if (max_abs == 0.0) {
        for (int i = 0; i < length; ++i)
            slices[i] = 0.0;
        return 1;
    }
    double* residual = static_cast<double*>(
        malloc(sizeof(double) * static_cast<size_t>(length)));
    if (residual == nullptr) return -1;
    for (int i = 0; i < length; ++i)
        residual[i] = values[i];
    int count = 0;
    while (count < cap) {
        double residual_max = 0.0;
        for (int i = 0; i < length; ++i) {
            const double magnitude =
                residual[i] < 0.0 ? -residual[i] : residual[i];
            if (magnitude > residual_max) residual_max = magnitude;
        }
        if (residual_max == 0.0) break;
        int exponent = 0;
        scheme_ii_frexp(residual_max, &exponent);
        const int shift = exponent - bits;
        double* slice = slices + static_cast<size_t>(count) * length;
        bool any = false;
        for (int i = 0; i < length; ++i) {
            const double value = residual[i];
            if (value == 0.0) {
                slice[i] = 0.0;
                continue;
            }
            int value_exponent = 0;
            const double magnitude = value < 0.0 ? -value : value;
            scheme_ii_frexp(magnitude, &value_exponent);
            if (value_exponent <= shift) {
                slice[i] = 0.0;
                continue;
            }
            const double scaled = scheme_ii_ldexp(value, -shift);
            const double digits = scheme_i_trunc(scaled);
            const double piece = scheme_ii_ldexp(digits, shift);
            slice[i] = piece;
            residual[i] = value - piece;
            if (piece != 0.0) any = true;
        }
        if (!any) break;
        ++count;
    }
    double leftover = 0.0;
    for (int i = 0; i < length; ++i) {
        const double magnitude = residual[i] < 0.0 ? -residual[i] : residual[i];
        if (magnitude > leftover) leftover = magnitude;
    }
    free(residual);
    if (leftover != 0.0) return -1;
    if (count == 0) {
        for (int i = 0; i < length; ++i)
            slices[i] = 0.0;
        return 1;
    }
    return count;
}

SCHEME_I_HD int scheme_i_slice_cap(const double* values, int length, int bits)
{
    int hi = 0;
    int lo = 0;
    bool any = false;
    const int step = bits < 1 ? 1 : bits;
    for (int i = 0; i < length; ++i) {
        if (values[i] == 0.0 || !scheme_ii_isfinite(values[i])) continue;
        int exponent = 0;
        const double magnitude = values[i] < 0.0 ? -values[i] : values[i];
        scheme_ii_frexp(magnitude, &exponent);
        if (!any || exponent > hi) hi = exponent;
        if (!any || exponent < lo) lo = exponent;
        any = true;
    }
    if (!any) return 1;
    // frexp exponents ignore the 53-bit significand below the leading
    // bit. span/step + 4 therefore drops a slice when that tail is not
    // aligned with the slice grid (bits == 14 and span == 4 with full
    // mantissas needs 5 slices, and the old cap is 4). The split then
    // fails a finite product.
    const int span = hi - lo;
    const int cap = (span + 53) / step + 2;
    return cap < 1 ? 1 : cap;
}

SCHEME_I_HD double schemeIProductRaw(const double* left, const double* right,
                                     int length)
{
    if (length < 0 || (length > 0 && (left == nullptr || right == nullptr)))
        return scheme_ii_nan();
    if (length == 0) return 0.0;
    const int bits = scheme_i_slice_bits(length);
    int cap = scheme_i_slice_cap(left, length, bits);
    const int right_cap = scheme_i_slice_cap(right, length, bits);
    if (right_cap > cap) cap = right_cap;
    if ((unsigned)cap > 65535u || (unsigned)length > 16777216u)
        return scheme_ii_nan();
    double* left_slices = static_cast<double*>(
        malloc(sizeof(double) * static_cast<size_t>(cap) * length));
    double* right_slices = static_cast<double*>(
        malloc(sizeof(double) * static_cast<size_t>(cap) * length));
    if (left_slices == nullptr || right_slices == nullptr) {
        free(left_slices);
        free(right_slices);
        return scheme_ii_nan();
    }
    const int left_count = scheme_i_split(left, length, bits, left_slices, cap);
    const int right_count =
        scheme_i_split(right, length, bits, right_slices, cap);
    ExactProductAccumulator total{};
    if (left_count > 0 && right_count > 0) {
        for (int a = 0; a < left_count; ++a) {
            const double* a_slice =
                left_slices + static_cast<size_t>(a) * length;
            double a_max = 0.0;
            for (int i = 0; i < length; ++i) {
                const double magnitude =
                    a_slice[i] < 0.0 ? -a_slice[i] : a_slice[i];
                if (magnitude > a_max) a_max = magnitude;
            }
            int a_exponent = 0;
            if (a_max != 0.0) scheme_ii_frexp(a_max, &a_exponent);
            const int a_unit = a_exponent - bits;
            for (int b = 0; b < right_count; ++b) {
                const double* b_slice =
                    right_slices + static_cast<size_t>(b) * length;
                double b_max = 0.0;
                for (int i = 0; i < length; ++i) {
                    const double magnitude =
                        b_slice[i] < 0.0 ? -b_slice[i] : b_slice[i];
                    if (magnitude > b_max) b_max = magnitude;
                }
                int b_exponent = 0;
                if (b_max != 0.0) scheme_ii_frexp(b_max, &b_exponent);
                const int b_unit = b_exponent - bits;
                double dot = 0.0;
                for (int i = 0; i < length; ++i) {
                    dot += scheme_ii_ldexp(a_slice[i], -a_unit) *
                           scheme_ii_ldexp(b_slice[i], -b_unit);
                }
                SchemeIIWide coefficient{};
                coefficient.negative = dot < 0.0;
                const double magnitude = dot < 0.0 ? -dot : dot;
                coefficient.limb[0] = static_cast<uint64_t>(magnitude);
                total.add(coefficient, a_unit + b_unit);
            }
        }
    }
    free(left_slices);
    free(right_slices);
    if (left_count < 0 || right_count < 0) return scheme_ii_nan();
    return total.value();
}
