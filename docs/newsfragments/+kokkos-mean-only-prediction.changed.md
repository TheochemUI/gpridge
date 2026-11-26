A device prediction that reads only the mean no longer copies the cross covariance and runs the triangular solve of its variance; the variance is computed when it is first asked for.
