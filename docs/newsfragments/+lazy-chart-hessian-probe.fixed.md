Conditioning an active posterior no longer evaluates chart curvature.
The Hessian-vector probe runs only when a Hessian is requested, so a
collinear valence angle does not throw while predicting an energy or a
force. A chart that does not provide directionalJacobian makes that
product refuse instead of differencing the Jacobian.
