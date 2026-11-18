Kokkos GP models retain an owned device factor across posterior queries.
Combined covariance solves keep their intermediate on the device, and
variance queries return only the column norms. A native benchmark reports
operation times and transfer counts for host, stateless, mutable-workspace
and immutable-factor routes.
