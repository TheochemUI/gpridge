The local band mode (`--nebmode gp_local`) converges on slabs whose free layers slide over fixed ones.
A band over fixed atoms keeps its net translation, so every substrate coordinate enters the tangent.
The springs of the mode now space the images by the local coordinates and act on them alone (`NEBPath::setSpringCoordinates`), and each round factors the substrate Hessian together with the stiffness the tangent adds across the path, the parallel gradient over the chord length (`NEBPath::tangentStiffness`).
With the bare Hessian a full-band step moved the rigid slide of the free slab several times too far: on the Pt(111) heptamer of OptBench two of 13 starts no longer converged and one island start reached another saddle.
