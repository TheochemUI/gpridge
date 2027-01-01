Near a measured derivative the local HS-SVD posterior can have finite
variances and an indefinite covariance. GPRidge checks the joint kernel
and recomputes the prediction error covariance before returning it.
