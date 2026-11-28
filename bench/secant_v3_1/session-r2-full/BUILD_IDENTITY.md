# Build B identity

The revision on every build-B row is
a4d7846bb1fbfd5f59cfad31270073082b413e9b.
That recorded id is not an object.
It was supplied by hand via --candidate-revision, with no rev-parse.
The harness that wrote the rows stored the argument as given.
a4d7846bbb48a54ed0ce525b1e9195aa51b566c2
is a series commit. The recorded id diverges from it at hex digit 10.
The build-B identity is the tree evidence in this note, not that
field.

c08071e82a365f6102f1a364143f279547b86e38 has tree
e9bb1c5f066d2e03afd4c1c66ce3cc0750a77904.
That was a local working commit and was exported in the r2 mbox.
The From-line is c08071e82a365f6102f1a364143f279547b86e38.
Applying the r2 kit reproduces its tree. The tree differs
from patch 06 tree 2fd6886467313a0bf33182cff8193c1d305ce047
only inside bench/. It adds only
bench/secant_v3/analyze.py and bench/secant_v3/campaign.py
on top of patch 06. Those files are not compiled.
This command produced no output:

    git diff --stat 2fd6886467313a0bf33182cff8193c1d305ce047 \
      e9bb1c5f066d2e03afd4c1c66ce3cc0750a77904 -- ':!bench'

Outside bench/, that tree is patch 06 tree
2fd6886467313a0bf33182cff8193c1d305ce047.
Without the path limit the diff is:

 bench/secant_v3/analyze.py  | 340 +++++++++++++++++++++++++++++++++++
 bench/secant_v3/campaign.py | 425 ++++++++++++++++++++++++++++++++++++++++++++
 2 files changed, 765 insertions(+)

Commit 2f3348e22e47db3d4c3abcb436319541db0f66ef has tree
6289271e6450b056707d1bc57838887266429a5b.
That was a local working commit and was exported in the r2 mbox.
The From-line is 2f3348e22e47db3d4c3abcb436319541db0f66ef.
Applying the r2 kit reproduces its tree. It adds
bench/secant_v3/analyze_v31.py and bench/secant_v3/campaign_v31.py
on top of c08071e8. Those files are not compiled.

6289271e against e9bb1c5f is 2 files:

 bench/secant_v3/analyze_v31.py  | 726 ++++++++++++++++++++++++++++++++++++++++
 bench/secant_v3/campaign_v31.py | 570 +++++++++++++++++++++++++++++++
 2 files changed, 1296 insertions(+)

6289271e against the patch 06 tree
2fd6886467313a0bf33182cff8193c1d305ce047
with no path limit is 4 files, 2061 insertions:

 bench/secant_v3/analyze.py      | 340 +++++++++++++++++++
 bench/secant_v3/analyze_v31.py  | 726 ++++++++++++++++++++++++++++++++++++++++
 bench/secant_v3/campaign.py     | 425 +++++++++++++++++++++++
 bench/secant_v3/campaign_v31.py | 570 +++++++++++++++++++++++++++++++
 4 files changed, 2061 insertions(+)

Both of those diffs are empty outside bench/.

checkout.txt records the branch movement around the build:
c08071e8 at 2026-11-21 04:11:03 UTC, then 2f3348e22 from
2026-11-21 04:14:23 UTC until 2026-11-21 20:48:05 UTC.
build-B.log has dependency "HEAD is now at" lines (5, 9, 13, 17,
19, and 181). It also has dependency HEAD lines 183, 185, 323, and
327. Those are dependency HEADs, not campaign HEADs. There is no
gpridge campaign HEAD. The B ninja file time
2026-11-21 04:24:31 UTC and the linked binary time 2026-11-21
04:29:42 UTC are unarchived observations from the measurement VM.
From those observations and checkout.txt, the inference is that
HEAD at configure was 2f3348e22 rather than c08071e8. That is not
established by the log. Both checkouts equal patch 06 outside
bench/. The inference is that the measured B binary is patch 06
code either way. The log does not record that checkout.

subprojects/potentials-schema.wrap is in neither tree. build-B.log
names subprojects/rgpot/subprojects/potentials-schema.wrap and does
not name a root subprojects/potentials-schema.wrap. Whether an
untracked root file of that name was present at configure time is
unknown.

The B binary sha256, hashed after the campaign on the measurement
VM, is
c978a5e32889ee1fb5b6bfc853735187ec0d10f8bee415fb76c4b407a3d4d9b4.

build-B.log is the B section of the build log with directories
replaced by <path>. Its sha256 is
de82eaba413368e3d02613987097b9e86596e515d5f0b8ce3b060f6c7299bc73.
