A GP arc-tail model that implements `prepareHessian` but returns no action
now fails the search curvature instead of differencing predicted gradients.
Models that do not implement `prepareHessian` still use that difference.
