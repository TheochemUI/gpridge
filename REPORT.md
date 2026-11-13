# Upstream fixes for the sanitizer findings that are not gpridge's

gpridge does not fork vesin or Iterative Rotations and Assignments. The
copies used by this tree are the rgpot wrap's vendored vesin and the ira
wrap. The guards below are the same edits as
`subprojects/packagefiles/rgpot/vesin-empty-reset.patch` and
`subprojects/packagefiles/ira/ira-unify-basis-bounds.patch`.

## vesin `GrowableNeighborList::reset`

Repository: the vesin sources vendored at
`third_party/vesin/vesin-single-build.cpp` in
[OmniPotentRPC/rgpot](https://github.com/OmniPotentRPC/rgpot) (and upstream
vesin). Under `-fsanitize=undefined`, a neighbor search aborts in the
debug `reset()`:

```text
vesin-single-build.cpp:1657: runtime error: null pointer passed as argument 1,
which is declared to never be null
```

A new list has `neighbors.length == 0` and `neighbors.pairs == nullptr`.
`reset()` still calls `memset` on that pointer. A zero byte count does not
make passing a null pointer defined. Skip the fill unless the length is
positive and `pairs` is non-null:

```cpp
if (size > 0 && this->neighbors.pairs != nullptr)
    std::memset(this->neighbors.pairs, 0b11111111, size * sizeof(size_t[2]));
```

The `shifts`, `distances`, and `vectors` fills already test their pointers.

## ira `ira_unify` basis indices

Repository:
[HaoZeke/IterativeRotationsAssignments](https://github.com/HaoZeke/IterativeRotationsAssignments)
at `e17babaa5e877a9bbd1bb13069730ec19988c57f`,
`src/m_ira_routines.f90`, subroutine `ira_unify`. Under
`-fsanitize=address`, `test_ira_align` dies with a heap-buffer-overflow at
the basis cutoff:

```text
m_ira_routines.f90:796 in ira_unify
dist_k = max(norm2(coords1(:, i)), norm2(coords1(:, j)))
```

`set_orthonorm_bas` fails for every pair of a collinear centre. Both `do`
loops then end normally, and gfortran leaves `i` and `j` at `nat1 + 1`.
The cutoff read is out of bounds. Remember the pair that actually
succeeded, and if none did, restore that centre and try the next one:

```fortran
fail = .true.
basis_i = 0
basis_j = 0
do i = 1, nat1
   do j = 1, nat1
      if (i == j) cycle
      call set_orthonorm_bas(coords1(:, i), coords1(:, j), beta, fail)
      if (.not. fail) then
         basis_i = i
         basis_j = j
         exit
      end if
   end do
   if (.not. fail) exit
end do
if (basis_i < 1 .or. basis_j < 1) then
   call permute_real_2d_back(nat1, 3, coords1, ord)
   call permute_int_1d_back(nat1, typ1, ord)
   do i = 1, nat1
      coords1(:, i) = coords1(:, i) + rc1
   end do
   cycle
end if
i = basis_i
j = basis_j
```

A structure with no basis still returns `ERR_TOO_SMALL_KMAX` once every
centre has been skipped, which is the path gpridge already turns into the
`cshda_svd` fallback.
