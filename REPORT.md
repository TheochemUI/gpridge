# Upstream patches for vesin and ira

These are meson wrap overlays. They are not edits to vendored sources in
this repository. `subprojects/rgpot` and `subprojects/ira` are wrap
checkouts. The files that git tracks are:

- `subprojects/rgpot.wrap` lists `rgpot/vesin-empty-reset.patch`
- `subprojects/ira.wrap` lists `ira/ira-unify-basis-bounds.patch`
- the patch texts live in `subprojects/packagefiles/`

Meson applies them when it extracts the wraps. Send the diffs below
upstream; they apply with `patch -p1` on the named trees.

## vesin

Tree: vesin sources as vendored by OmniPotentRPC/rgpot at
`third_party/vesin/vesin-single-build.cpp` (the same `reset()` is in
upstream vesin). A debug build calls `memset` on `neighbors.pairs` when a
new list still has length 0 and a null pointer. `memset` of a null pointer
is undefined even when the byte count is 0, and `-fsanitize=undefined`
aborts there.

```diff
diff --git a/third_party/vesin/vesin-single-build.cpp b/third_party/vesin/vesin-single-build.cpp
--- a/third_party/vesin/vesin-single-build.cpp
+++ b/third_party/vesin/vesin-single-build.cpp
@@ -1654,8 +1654,9 @@ void GrowableNeighborList::grow(size_t new_size) {
 void GrowableNeighborList::reset() {
 #ifndef NDEBUG
     auto size = this->neighbors.length;
-    // set all allocated data to a bit pattern that maps to NaN for double
-    std::memset(this->neighbors.pairs, 0b11111111, size * sizeof(size_t[2]));
+    // A fresh list has length 0 and a null pairs pointer. memset of a
+    // null pointer is undefined even when the byte count is 0.
+    if (size > 0 && this->neighbors.pairs != nullptr)
+        std::memset(this->neighbors.pairs, 0b11111111, size * sizeof(size_t[2]));
 
     if (this->neighbors.shifts != nullptr) {
         std::memset(this->neighbors.shifts, 0b11111111, size * sizeof(int32_t[3]));
```

If the upstream file is vesin's own `src` rather than rgpot's
`third_party/vesin/` copy, the same hunk applies to `GrowableNeighborList::reset`.

## ira

Tree: HaoZeke/IterativeRotationsAssignments at
`e17babaa5e877a9bbd1bb13069730ec19988c57f`, `src/m_ira_routines.f90`,
subroutine `ira_unify`. After both basis loops finish without a successful
`set_orthonorm_bas`, gfortran leaves `i` and `j` at `nat1 + 1`. The next
statement reads `coords1(:, i)`, which is a heap-buffer-overflow under
AddressSanitizer. Collinear centres take this path. Keep the indices of the
pair that succeeded, and if there is none, restore that centre and try the
next one.

```diff
diff --git a/src/m_ira_routines.f90 b/src/m_ira_routines.f90
--- a/src/m_ira_routines.f90
+++ b/src/m_ira_routines.f90
@@ -683,6 +683,7 @@ contains
     integer(ip), dimension(3) :: gamma_idx
     integer(ip) :: count
     integer(ip) :: ord(nat1)
+    integer(ip) :: basis_i, basis_j
 
     ierr = ERR_OTHER
@@ -768,6 +769,9 @@ contains
        !! distortions as possible.
        !!
+       fail = .true.
+       basis_i = 0
+       basis_j = 0
        do i = 1, nat1
           do j = 1, nat1
              if (i == j) cycle
@@ -776,11 +780,28 @@ contains
              call set_orthonorm_bas(coords1(:, i), coords1(:, j), beta, fail)
-             !! exit on first non-failed basis
-             if (.not. fail) exit
+             !! exit on first non-failed basis. After a normal loop exit the
+             !! index is nat+1, so keep the successful pair separately.
+             if (.not. fail) then
+                basis_i = i
+                basis_j = j
+                exit
+             end if
           end do
           if (.not. fail) exit
        end do
+       if (basis_i < 1 .or. basis_j < 1) then
+          !! Collinear centres have no basis. Restore this centre and try
+          !! the next one instead of reading coords1(:, nat+1).
+          call permute_real_2d_back(nat1, 3, coords1, ord)
+          call permute_int_1d_back(nat1, typ1, ord)
+          do i = 1, nat1
+             coords1(:, i) = coords1(:, i) + rc1
+          end do
+          cycle
+       end if
+       i = basis_i
+       j = basis_j
        ! write(*,*) '1 in',i,j
```

A structure with no basis still returns `ERR_TOO_SMALL_KMAX` after every
centre is skipped. gpridge already turns that error into the `cshda_svd`
fallback.
