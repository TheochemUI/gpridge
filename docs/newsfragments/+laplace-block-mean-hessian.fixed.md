The Laplace mixture posterior-mean Hessian-vector product now also
differentiates the block-assembled mean, not only the alpha-K contraction.
Both are the weighted sum of exact pair-kernel products. A factor that
cannot be contracted fails the product instead of differencing four
gradient predictions. A posterior that is not available uses the MAP
mean's own derivative.
