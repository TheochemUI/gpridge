The training-kernel geometry cache (three per-pair-type n_conf x n_conf
derivative fields for each of the (1+D)(2+D)/2 blocks) is streamed when it
would not fit half of the available physical memory: the blocks keep only
their descriptors and each consumer rebuilds a block's tensors from the stored
per-dimension coordinate blocks as it walks them. The cache scaled as
configurations squared times dimensions squared: 811 MB at 52 rows and 15 GB
at 225 rows on 16_h2po4_anion (22 dof), the OOM killer at 300, and every
large Birkholz cell timed out inside it.
