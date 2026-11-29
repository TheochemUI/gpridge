# Revision corrigendum

The build B revision recorded at
bench/secant_v3_1/session-r2-full/results.md:6, at sessions.csv:12 and on
each of the 720 build-B rows, and at summary.csv:2, is

a4d7846bb1fbfd5f59cfad31270073082b413e9b.

That recorded id is not an object. It was supplied by hand via
--candidate-revision, with no rev-parse. The rows are left as
recorded. The build-B identity is established by
bench/secant_v3_1/session-r2-full/BUILD_IDENTITY.md, from the tree
evidence, not by this field.

The series commit is

a4d7846bbb48a54ed0ce525b1e9195aa51b566c2

with tree

2fd6886467313a0bf33182cff8193c1d305ce047.

The recorded id diverges from that commit at hex digit 10.
