# Upstream notes

Nothing in this note has been filed.
Each section says whether the project needs a report.
A section whose status is closed is kept as a record of the finding and needs no action.
The pinned revisions and the overlay patches of the crates that gpridge depends on are in `docs/dev/upstream-requests.md`.
A candidate has a proposed title and a body in the form that the project asks for.
vesin and rgpot have no issue or pull request template, so their bodies give what and why, a minimal example, the output before and after, the tests and the commands that reproduce it.
The gfortran body gives what GCC asks for: the compiler version, the system, the command line, the source and the output.
A filed GCC report also needs the full `gfortran -v` output of the compiler that ran the example.
In the output blocks, `...` replaces an address or a build ID, and `..` replaces a byte of a sanitizer memory dump.

## toml++: malformed values reach parser assertions

Status: closed. Upstream master has the fix, so there is nothing to file.

### What and why

toml++ 3.4.0, the latest release, asserts in three places that malformed input can reach:

- `parse_value` requires that a value does not start with a terminator, but an array element can, as in `a=[}`.
- The value-type scan after a date-time rescan requires the same, but `val = 1987-03-16 1#` stops the rescan before the `#`.
- `parse_time` requires a digit, but `val = 1987-03-16T:` has a colon after the `T`.

A build with assertions aborts on each of these inputs.
Under `NDEBUG`, `TOML_ASSERT_ASSUME` is an assumption, so the same inputs have undefined behavior.
Fuzzing the gpridge configuration loader found the first case, an array element that starts with a terminator, as the 14-byte input `a=[[[[[[}"i.i$`.
Pull request 321, merged on 2026-11-01, reports all three as parse errors.
The regression test for issue 313, `a = 2026-10-13 1`, came with pull request 314, and pull request 321 also fixes that input.
Earlier, pull request 305, merged on 2026-07-21 for issue 295, fixed the Unicode classifier that reached `TOML_UNREACHABLE` on a bare key with non-ASCII letters, such as `bÞҤd_`.
`subprojects/tomlplusplus.wrap` pins the source archive of `3c71044e` on master, the default branch, which has all three pull requests.

### Minimal example

`parse_mwe.cpp` parses the file named on its command line:

```cpp
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <toml++/toml.hpp>

int main(int argc, char** argv)
{
    if (argc != 2) return 64;
    std::ifstream in(argv[1], std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(in)),
                            std::istreambuf_iterator<char>());
    try {
        const auto table = toml::parse(std::string_view{bytes});
        std::printf("parsed, %zu top-level keys\n", table.size());
        return 2;
    } catch (const toml::parse_error& err) {
        std::printf("toml::parse_error: %.*s\n",
                    static_cast<int>(err.description().size()),
                    err.description().data());
        return 0;
    }
}
```

### Before

The first loop of the repro runs the example built with the toml++ 3.4.0 single header, one run for each of the three inputs.
Its output is below, apart from the line that bash adds for each abort:

```
mwe-3.4.0: v3.4.0/toml++/toml.hpp:14994: node_ptr toml::impl::parser::parse_value(): Assertion `!is_value_terminator(*cp)' failed.
exit 134
mwe-3.4.0: v3.4.0/toml++/toml.hpp:15080: auto toml::impl::parser::parse_value()::(anonymous class)::operator()() const: Assertion `!is_value_terminator(*cp)' failed.
exit 134
mwe-3.4.0: v3.4.0/toml++/toml.hpp:14790: time toml::impl::parser::parse_time(bool): Assertion `is_decimal_digit(*cp)' failed.
exit 134
```

### After

The second loop runs the example built at `3c71044e`, which gives:

```
toml::parse_error: Error while parsing array: expected value or closing ']', saw '}'
exit 0
toml::parse_error: Error while parsing key-value pair: expected a comment or whitespace, saw '1'
exit 0
toml::parse_error: Error while parsing date-time: expected 2-digit hour, saw ':'
exit 0
```

### Tests

Fifteen inputs went through the example, given here in `printf` notation:

```
input                   3.4.0                  3c71044e
a=[[[[[[}"i.i$          assertion, exit 134    parse error
b\xc3\x9e\xd2\xa4d_\n   TOML_UNREACHABLE       parse error
a=[}                    assertion, exit 134    parse error
a=[ }                   assertion, exit 134    parse error
a=[1,}                  assertion, exit 134    parse error
a=[#c\n}                assertion, exit 134    parse error
a=[\xc2\x851]           assertion, exit 134    parse error
a=[\xe2\x80\xa81]       assertion, exit 134    parse error
a=[\xe2\x80\xa91]       assertion, exit 134    parse error
val = 1987-03-16 1#     assertion, exit 134    parse error
val = 1987-03-16 1,     assertion, exit 134    parse error
val = 1987-03-16T:      assertion, exit 134    parse error
val = 1987-03-16t,      parse error            parse error
a = 2026-10-13 1\n      assertion, exit 134    parse error
a={b=}                  parse error            parse error
```

The second input is the bare key `bÞҤd_`, and UndefinedBehaviorSanitizer reports the unreachable point that it reaches in 3.4.0.
The toml++ test suite at `3c71044e` passes its C and `en_US.utf8` runs, 46,985 assertions in 60 test cases.
Its other seven runs stop at startup with `locale::facet::_S_create_c_locale name not valid`, because the test machine has no other locales.
In gpridge, `TomlConfigLoader.MalformedValueIsAParseError` and `TomlConfigLoader.NonAsciiBareKeyIsAParseError` load these inputs and expect a parse error.

### Repro

In a clone of `https://github.com/marzer/tomlplusplus.git`, with the example saved as `parse_mwe.cpp`:

```
git checkout 3c71044e1e1bcfc50391d0d93e63609295ad3e18
mkdir -p v3.4.0/toml++ && git show v3.4.0:toml.hpp > v3.4.0/toml++/toml.hpp
flags='-std=c++20 -g -O1 -fsanitize=undefined -fno-sanitize-recover=undefined'
clang++ $flags -I v3.4.0 parse_mwe.cpp -o mwe-3.4.0
clang++ $flags -I include parse_mwe.cpp -o mwe-3c71044e
printf 'a=[[[[[[}"i.i$' > array.toml
printf 'val = 1987-03-16 1#' > rescan.toml
printf 'val = 1987-03-16T:' > hour.toml
for f in array.toml rescan.toml hour.toml; do ./mwe-3.4.0 $f; echo "exit $?"; done
for f in array.toml rescan.toml hour.toml; do ./mwe-3c71044e $f; echo "exit $?"; done
```

## vesin: the debug reset passes a null pointer to memset

Status: candidate.
No vesin issue or pull request mentions it.

Proposed title: `GrowableNeighborList::reset` passes a null pointer to `memset` on an empty pair list

### What and why

Without `NDEBUG`, `GrowableNeighborList::reset` in `vesin/src/cpu/cell_list.cpp` fills the pair, shift, distance and vector arrays with all-ones bytes.
A fresh `VesinNeighborList` has a length of 0 and a null `pairs` pointer, and `vesin_neighbors` calls `reset` on it before it stores a pair.
C17 7.24.1 requires valid pointer arguments for `memset` even when the count is 0, and glibc declares the first argument nonnull.
UndefinedBehaviorSanitizer, with clang and with GCC, reports the pair fill as a null pointer passed as argument 1.
The pair fill does not test its pointer, although the shift, distance and vector fills do.
An empty list has nothing to fill, so the pair fill can be skipped when the length is 0.
The unguarded fill is in v0.5.7 through v0.6.2 and on main at `8dc57538`.

### Minimal example

```cpp
#include <vesin.h>

// One point and a cutoff of 1.5 in a 10 x 10 x 10 periodic box have no pairs,
// so reset() runs on a fresh list whose pairs pointer is still null.
int main() {
  VesinNeighborList neighbors{};
  VesinOptions options{};
  options.cutoff = 1.5;
  options.full = true;
  bool periodic[3] = {true, true, true};
  double box[3][3] = {{10, 0, 0}, {0, 10, 0}, {0, 0, 10}};
  double points[1][3] = {{0, 0, 0}};
  VesinDevice device = {VesinCPU, 0};
  const char *error = nullptr;
  int status = vesin_neighbors(points, 1, box, periodic, device, options,
                               &neighbors, &error);
  int pairs = static_cast<int>(neighbors.length);
  vesin_free(&neighbors);
  return status == 0 && pairs == 0 ? 0 : 2;
}
```

### Before

On main, clang 18 reports the null pointer:

```
vesin/src/cpu/cell_list.cpp:878:17: runtime error: null pointer passed as argument 1, which is declared to never be null
/usr/include/string.h:61:62: note: nonnull attribute specified here
    #0 0x... in vesin::cpu::GrowableNeighborList::reset() vesin/src/cpu/cell_list.cpp:878:5
    #1 0x... in vesin::cpu::cell_list_neighbors(vesin::cpu::Vector const*, unsigned long, vesin::cpu::BoundingBox, VesinOptions, vesin::cpu::CellListBuffersCPU&, VesinNeighborList&, unsigned long&) vesin/src/cpu/cell_list.cpp:253:15
    #2 0x... in vesin::cpu::neighbors(vesin::cpu::Vector const*, unsigned long, vesin::cpu::BoundingBox, VesinOptions, VesinNeighborList&) vesin/src/cpu/neighbors.cpp:52:9
    #3 0x... in vesin_neighbors vesin/src/vesin.cpp:138:13
    #4 0x... in main mwe.cpp:15:16
    #5 0x...  (/lib/x86_64-linux-gnu/libc.so.6+0x...) (BuildId: ...)
    #6 0x... in __libc_start_main (/lib/x86_64-linux-gnu/libc.so.6+0x...) (BuildId: ...)
    #7 0x... in _start (mwe+0x...) (BuildId: ...)

SUMMARY: UndefinedBehaviorSanitizer: undefined-behavior vesin/src/cpu/cell_list.cpp:878:17
exit 1
```

With `g++` in place of `clang++`, GCC 13 reports the same line, at column 16.

### After

With the change below, the program exits 0 under clang 18 and GCC 13.

```diff
--- a/vesin/src/cpu/cell_list.cpp
+++ b/vesin/src/cpu/cell_list.cpp
@@ -875,7 +875,9 @@
 #ifndef NDEBUG
     auto size = this->neighbors.length;
     // set all allocated data to a bit pattern that maps to NaN for double
-    std::memset(this->neighbors.pairs, 0b11111111, size * sizeof(size_t[2]));
+    if (size != 0) {
+        std::memset(this->neighbors.pairs, 0b11111111, size * sizeof(size_t[2]));
+    }

     if (this->neighbors.shifts != nullptr) {
         std::memset(this->neighbors.shifts, 0b11111111, size * sizeof(int32_t[3]));
```

### Tests

The example fails before the change and passes after it, under clang 18 and GCC 13, on main and on the 0.6.0 amalgamation that rgpot vendors.
gpridge has the same guard in `subprojects/packagefiles/rgpot/vesin-null-memset.patch`, which patches that amalgamation, and its sanitizer suite reports nothing from vesin.

### Repro

In a clone of `https://github.com/Luthaf/vesin.git`, with the example saved as `mwe.cpp`:

```
clang++ -std=c++17 -g -O0 -UNDEBUG -fsanitize=undefined -pthread -I vesin/include \
  vesin/src/vesin.cpp vesin/src/cpu/neighbors.cpp vesin/src/cpu/cell_list.cpp \
  vesin/src/cpu/verlet.cpp vesin/src/cpu/threadpool.cpp vesin/src/cuda/cuda_stub.cpp \
  mwe.cpp -o mwe
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 ./mwe; echo "exit $?"
```

`cuda_stub.cpp` replaces the CUDA sources, so the example builds without a GPU toolchain.

## rgpot: the registry constructors downcast before the derived object exists

Status: candidate.
rgpot main at `d4c56814` has the same constructors, and no rgpot issue or pull request mentions them.

Proposed title: registry: link `registry` nodes instead of casting `this` to the derived type during construction

### What and why

`rgpot::Potential<Derived>` derives from `PotentialBase` and then from `registry<Derived>`, which keeps a list of live instances.
Both `registry` constructors in `CppCore/rgpot/PotHelpers.hpp` store `static_cast<T *>(this)` as the head of that list.
They run before `Derived` is constructed, while the object is still a `PotentialBase`.
The lifetime of the `Derived` object has not begun ([basic.life]), and a `static_cast` from a base pointer to a derived pointer is undefined unless the base is part of a derived object ([expr.static.cast]).
UndefinedBehaviorSanitizer, with clang and with GCC, reports the cast as a downcast of an address that does not point to an object of the derived type.
If `head`, `prev` and `next` have the type `registry *`, the constructors can store `this`, and no cast runs.
Nothing outside `PotHelpers.hpp` reads those three members.

### Minimal example

```cpp
#include "rgpot/PotHelpers.hpp"

// The base order of rgpot::Potential<Derived> in CppCore/rgpot/Potential.hpp:
// the polymorphic PotentialBase, then registry<Derived>.
struct PotentialBase {
  virtual ~PotentialBase() = default;
};

template <typename Derived>
struct Potential : PotentialBase, rgpot::registry<Derived> {};

struct LJ : Potential<LJ> {};

int main() {
  LJ first;
  LJ copy(first);
  return rgpot::registry<LJ>::count.load() == 2 ? 0 : 1;
}
```

### Before

Clang 18 reports the cast on main:

```
CppCore/rgpot/PotHelpers.hpp:46:12: runtime error: downcast of address 0x... which does not point to an object of type 'LJ'
0x...: note: object is of type 'PotentialBase'
 .. .. .. ..  .. .. .. .. .. .. .. ..  .. .. .. .. .. .. .. ..  .. .. .. .. .. .. .. ..  .. .. .. ..
              ^~~~~~~~~~~~~~~~~~~~~~~
              vptr for 'PotentialBase'
    #0 0x... in rgpot::registry<LJ>::registry() CppCore/rgpot/PotHelpers.hpp:46:12
    #1 0x... in Potential<LJ>::Potential() mwe.cpp:10:8
    #2 0x... in LJ::LJ() mwe.cpp:12:8
    #3 0x... in main mwe.cpp:15:6
    #4 0x...  (/lib/x86_64-linux-gnu/libc.so.6+0x...) (BuildId: ...)
    #5 0x... in __libc_start_main (/lib/x86_64-linux-gnu/libc.so.6+0x...) (BuildId: ...)
    #6 0x... in _start (mwe+0x...) (BuildId: ...)

SUMMARY: UndefinedBehaviorSanitizer: undefined-behavior CppCore/rgpot/PotHelpers.hpp:46:12
exit 1
```

The example built with GCC 13 stops at the same line and column.

### After

After the change below, both compilers build an example that exits 0.

```diff
diff --git a/CppCore/rgpot/PotHelpers.hpp b/CppCore/rgpot/PotHelpers.hpp
--- a/CppCore/rgpot/PotHelpers.hpp
+++ b/CppCore/rgpot/PotHelpers.hpp
@@ -31,9 +31,9 @@
   static std::atomic<size_t> count; //!< Total number of active instances.
   static std::atomic<size_t>
       forceCalls;   //!< Global counter for force evaluations.
-  static T *head;   //!< Pointer to the head of the linked list.
-  T *prev;                  //!< Pointer to the previous instance in the list.
-  T *next;                  //!< Pointer to the next instance in the list.
+  static registry *head; //!< Pointer to the head of the linked list.
+  registry *prev;        //!< Pointer to the previous registry node.
+  registry *next;        //!< Pointer to the next registry node.

 protected:
   /**
@@ -43,7 +43,7 @@
     ++count;
     prev = nullptr;
     next = head;
-    head = static_cast<T *>(this);
+    head = this;
     if (next) {
       next->prev = head;
     }
@@ -57,7 +57,7 @@
     ++count;
     prev = nullptr;
     next = head;
-    head = static_cast<T *>(this);
+    head = this;
     if (next) {
       next->prev = head;
     }
@@ -91,7 +91,7 @@

 template <typename T> std::atomic<size_t> registry<T>::count{0};
 template <typename T> std::atomic<size_t> registry<T>::forceCalls{0};
-template <typename T> T *registry<T>::head = nullptr;
+template <typename T> registry<T> *registry<T>::head = nullptr;

 /**
  * @brief Zeroes the members of a ForceOut structure.
```

### Tests

Under clang 18 and GCC 13, the example fails without the change and passes with it.
gpridge carries the change as `subprojects/packagefiles/rgpot/registry-construction.patch`, and its sanitizer suite reports no downcast.

### Repro

The working directory is a clone of `https://github.com/OmniPotentRPC/rgpot.git`, with the example saved as `mwe.cpp`:

```
clang++ -std=c++20 -g -O0 -fsanitize=undefined -I CppCore mwe.cpp -o mwe
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 ./mwe; echo "exit $?"
```

## rgpot: the `CxxLayout` static assertions do not compile with GCC sanitizers

Status: candidate for rgpot.
The compiler side is GCC bug 71962, open since 2016, and GCC bug 97913, open since 2020, so there is nothing to file with GCC.
gpridge does not carry this change, so a gpridge build with GCC and `-Db_sanitize=address,undefined` still stops in `CxxLayout.cc`.
rgpot main at `d4c56814` has the same assertions, and no rgpot issue or pull request mentions them.

Proposed title: abi: look up the soversion row by index, so that GCC compiles the CxxLayout assertions under -fsanitize=undefined

### What and why

Two `static_assert`s in `CppCore/rgpot/abi/CxxLayout.cc` compare `find_soversion_entry(kCxxPlatformTag)` with `nullptr`.
`platform_soversion_ok()`, which a third `static_assert` calls, compares the same pointer with `nullptr`.
With `-fsanitize=undefined`, `null`, `nonnull-attribute` or `returns-nonnull-attribute`, GCC 13, 14, 15 and 16 reject that comparison in a constant expression.
Those options turn off `-fdelete-null-pointer-checks`, and `-fno-delete-null-pointer-checks` alone gives the same error.
Clang 18 accepts the code with each of these options.
A lookup that returns the index of the row leaves no pointer to compare.

### Minimal example

```cpp
#include <array>

struct Entry {
  int tag;
  unsigned long hash;
};

inline constexpr std::array<Entry, 2> kTable{{{1, 10}, {2, 20}}};

constexpr const Entry *find_entry(int tag) {
  for (const Entry &e : kTable) {
    if (e.tag == tag) {
      return &e;
    }
  }
  return nullptr;
}

static_assert(find_entry(1) != nullptr, "row 1 exists");
static_assert(find_entry(3) == nullptr, "row 3 does not exist");

int main() { return 0; }
```

`g++ -std=c++20 -fsyntax-only -fsanitize=undefined` rejects line 19, and the same command without `-fsanitize=undefined` accepts it.

### Before

On main, the repro prints the following with GCC 13.
The first command is the `CxxLayout.cc` compile of a sanitizer build, and the other three compile the minimal example:

```
CppCore/rgpot/abi/CxxLayout.cc:9:77: error: non-constant condition for static assertion
CppCore/rgpot/abi/CxxLayout.cc:9:77: error: '(((const rgpot::abi::CxxSoversionEntry*)(& rgpot::abi::kCxxSoversionTable.std::array<rgpot::abi::CxxSoversionEntry, 5>::_M_elems)) != 0)' is not a constant expression
CppCore/rgpot/abi/CxxLayout.cc:12:48: error: non-constant condition for static assertion
In file included from CppCore/rgpot/abi/CxxLayout.cc:5:
CppCore/rgpot/abi/CxxLayout.cc:12:48:   in 'constexpr' expansion of 'rgpot::abi::platform_soversion_ok()'
CppCore/rgpot/abi/CxxLayout.hpp:386:11: error: '(((const rgpot::abi::CxxSoversionEntry*)(& rgpot::abi::kCxxSoversionTable.std::array<rgpot::abi::CxxSoversionEntry, 5>::_M_elems)) == 0)' is not a constant expression
exit 1
exit 0
mwe.cpp:19:29: error: non-constant condition for static assertion
mwe.cpp:19:29: error: '(((const Entry*)(& kTable.std::array<Entry, 2>::_M_elems)) != 0)' is not a constant expression
exit 1
mwe.cpp:19:29: error: non-constant condition for static assertion
mwe.cpp:19:29: error: '(((const Entry*)(& kTable.std::array<Entry, 2>::_M_elems)) != 0)' is not a constant expression
exit 1
```

GCC 14 gives the same errors for `CxxLayout.cc` with `-fsanitize=address,undefined`, `-fsanitize=undefined` and `-fsanitize=null`, and clang 18 compiles it with each of them.

### After

With the change below, `CxxLayout.cc` compiles under GCC 13, GCC 14 and clang 18, with and without `-fsanitize=address,undefined`, `-fsanitize=undefined` and `-fsanitize=null`.

```diff
--- a/CppCore/rgpot/abi/CxxLayout.hpp
+++ b/CppCore/rgpot/abi/CxxLayout.hpp
@@ -222,6 +222,18 @@
   return nullptr;
 }

+/// Row of `tag` in `kCxxSoversionTable`, or the table size when it has none.
+/// Constant expressions use the index: GCC rejects comparing the address of a
+/// row with nullptr in one under -fsanitize=undefined (GCC bug 71962).
+constexpr std::size_t find_soversion_index(const char *tag) noexcept {
+  for (std::size_t i = 0; i < kCxxSoversionTable.size(); ++i) {
+    if (cxx_tag_eq(kCxxSoversionTable[i].tag, tag)) {
+      return i;
+    }
+  }
+  return kCxxSoversionTable.size();
+}
+
 constexpr bool soversion_tags_unique() noexcept {
   for (std::size_t i = 0; i < kCxxSoversionTable.size(); ++i) {
     for (std::size_t j = i + 1; j < kCxxSoversionTable.size(); ++j) {
@@ -376,17 +388,17 @@

 /// Recorded no-cache hash for this platform, or 0 when it has no row.
 constexpr std::uint64_t recorded_layout_hash() noexcept {
-  const CxxSoversionEntry *row = find_soversion_entry(kCxxPlatformTag);
-  return row == nullptr ? 0 : row->hash;
+  const std::size_t row = find_soversion_index(kCxxPlatformTag);
+  return row == kCxxSoversionTable.size() ? 0 : kCxxSoversionTable[row].hash;
 }

 /// True when this platform has no row, or the row matches `header_stamp`.
 constexpr bool platform_soversion_ok() noexcept {
-  const CxxSoversionEntry *row = find_soversion_entry(kCxxPlatformTag);
-  if (row == nullptr) {
+  const std::size_t row = find_soversion_index(kCxxPlatformTag);
+  if (row == kCxxSoversionTable.size()) {
     return true;
   }
-  return header_stamp().hash == row->hash;
+  return header_stamp().hash == kCxxSoversionTable[row].hash;
 }

 /// What the loaded library was built with.
--- a/CppCore/rgpot/abi/CxxLayout.cc
+++ b/CppCore/rgpot/abi/CxxLayout.cc
@@ -6,15 +6,15 @@

 #if !defined(RGPOT_HAS_CACHE)
 #if defined(RGPOT_CXX_PLATFORM_LISTED)
-static_assert(rgpot::abi::find_soversion_entry(rgpot::abi::kCxxPlatformTag) !=
-                  nullptr,
+static_assert(rgpot::abi::find_soversion_index(rgpot::abi::kCxxPlatformTag) !=
+                  rgpot::abi::kCxxSoversionTable.size(),
               "platform marked listed but missing from kCxxSoversionTable");
 static_assert(rgpot::abi::platform_soversion_ok(),
               "C++ layout hash changed for this platform; bump kCxxSoversion "
               "and kCxxSoversionTable");
 #else
-static_assert(rgpot::abi::find_soversion_entry(rgpot::abi::kCxxPlatformTag) ==
-                  nullptr,
+static_assert(rgpot::abi::find_soversion_index(rgpot::abi::kCxxPlatformTag) ==
+                  rgpot::abi::kCxxSoversionTable.size(),
               "kCxxSoversionTable has this platform; add its listed guard");
 #pragma message(                                                           \
     "rgpot: no kCxxSoversionTable entry for " RGPOT_CXX_PLATFORM_TAG        \
```

`find_soversion_entry` stays for callers outside the constant expressions.

### Tests

`CxxLayout.cc` fails before the change and compiles after it, under GCC 13 and GCC 14 with the three sanitizer settings.
A program that prints `recorded_layout_hash()`, `header_stamp().hash` and `platform_soversion_ok()` gives the same output with both versions on `linux-x86_64-libstdc++-lp64`.
The minimal example fails under GCC 15 and GCC 16 in the same way, and the index form of it compiles there.

### Repro

In a clone of `https://github.com/OmniPotentRPC/rgpot.git`, with the minimal example saved as `mwe.cpp`:

```
flags='-std=c++20 -fsyntax-only -fno-diagnostics-show-caret'
g++ $flags -O2 -fsanitize=address,undefined -I CppCore CppCore/rgpot/abi/CxxLayout.cc; echo "exit $?"
g++ $flags mwe.cpp; echo "exit $?"
g++ $flags -fsanitize=undefined mwe.cpp; echo "exit $?"
g++ $flags -fno-delete-null-pointer-checks mwe.cpp; echo "exit $?"
```

## gfortran: an elemental defined assignment to an array skips a finalization

Status: candidate for GCC Bugzilla, component fortran.
The search below found no report of this case.

Proposed title: Function result not finalized when assigned to an array by an impure elemental defined assignment

### Description

Paragraph 5 of F2018 7.5.6.3 has the rule that the result of a nonpointer function referenced in an executable construct is finalized after the innermost executable construct that contains the reference.
gfortran finalizes the result of `make(1)` in `scalar = make(1)`, but not that of `make(2)` in `array = make(2)`.
There, `array` has two elements, and `=` is an impure elemental type-bound defined assignment.
In gpridge, the defined assignment of `AtomsConfig` counts references to a C handle, and its final procedure releases one, so the unfinalized result kept the handle alive.
gpridge now assigns the result to a scalar and then the scalar to the array.

### Source

```fortran
module counted
  implicit none
  private
  public :: t, make, finals
  type :: t
    integer :: id = 0
  contains
    procedure, private :: assign
    generic :: assignment(=) => assign
    final :: finish
  end type
  ! finals(i) counts finalizations of an object whose id is i. Only a result
  ! of make has a positive id: assign stores the negated id in its target.
  integer :: finals(3) = 0
contains
  function make(id) result(r)
    integer, intent(in) :: id
    type(t) :: r
    r%id = id
  end function
  impure elemental subroutine assign(self, other)
    class(t), intent(inout) :: self
    type(t), intent(in) :: other
    self%id = -other%id
  end subroutine
  impure elemental subroutine finish(self)
    type(t), intent(inout) :: self
    if (self%id > 0) finals(self%id) = finals(self%id) + 1
  end subroutine
end module

program finalize
  use counted
  implicit none
  call run()
contains
  subroutine run()
    type(t) :: scalar, array(2), fresh
    scalar = make(1)
    print '(a, i0)', 'scalar = make(1): result finalized ', finals(1)
    array = make(2)
    print '(a, i0)', 'array = make(2): result finalized ', finals(2)
    fresh = make(3)
    array = fresh
    print '(a, i0)', 'fresh = make(3); array = fresh: result finalized ', finals(3)
  end subroutine
end program
```

### Command and output

`gfortran -o finalize finalize.f90 && ./finalize` prints the same three lines with gfortran 13.3.0 and 14.2.0 (Ubuntu 24.04, x86_64-linux-gnu) and 15.3.0 and 16.2.0 (conda-forge, x86_64-conda-linux-gnu):

```
scalar = make(1): result finalized 1
array = make(2): result finalized 0
fresh = make(3); array = fresh: result finalized 1
```

The second line should end in 1.

### Duplicate search

- This case is not among the 41 bugs that the finalization tracker, bug 37336, depends on.
- The nearest are bug 65347, a final subroutine not called for a function result, and bug 106576, finalization of temporaries from functions, and both are fixed.
- The open bugs 110626, 125427, 125428 and 125429 are about finalization in an assignment, but each reports a different symptom: a duplicated finalization, a double evaluation of the left side, dropped initialization code and a temporary used out of scope.
- Bug 57696 is the only other bug that Bugzilla quick searches of component fortran add, and it is about defined assignment of allocatable components; the searches were "finalization function result", "finalization elemental", "final elemental assignment" and "finalization array assignment".

## gfortran: main-program variables do not get the `save` attribute

Status: closed. GCC bug 55207 has described this since 2012, so there is nothing to file.

Fortran 2008 5.3.16 gives a variable declared in a main program the `save` attribute.
gfortran does not give it that attribute.
LeakSanitizer then reports an allocatable array of the main program as a direct leak when the program ends.
With gfortran 13, 14, 15 and 16, this program has a 4000-byte leak, and it reports nothing when `kept` is declared `save` or deallocated:

```fortran
program leak
  implicit none
  real, allocatable :: kept(:)
  allocate(kept(1000))
  kept = 1
  print '(a, f6.0)', 'sum ', sum(kept)
end program
```

The Muller-Brown example and the search test in gpridge therefore deallocate their energy arrays.
