The elja Birkholz board runner (`bench/elja/scripts/elja_board3.sbatch`) takes
an `ORACLE=metatomic|uma` switch. The charged cells 16_oxirane and 19_sn2 are
skipped only on PET-MAD, which has no charge input; under UMA they run on the
per-composition AOTI packages minted with the cell's charge and multiplicity
from `staged/<label>/oracle.json`, passed to `gprn` as `--uma-charge`/`--uma-spin`.
