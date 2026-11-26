`Pullback::meanHessianVector` on internal-coordinate charts now uses the
exact directional derivative of the chart Jacobian, computed by
forward-over-forward AutoDiff of each bond, angle, dihedral and linear-bend
primitive, instead of a four-point difference of the Jacobian.
`CoordinateChart` gains `directionalJacobian`; a chart that does not
provide it makes the Hessian-vector product refuse instead of differencing.
