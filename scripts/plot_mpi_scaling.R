#!/usr/bin/env Rscript
# MPI scaling figures for the gpr_optim tutorial.
# Produces two plots:
#   1. Strong scaling (wall time vs ranks) for CuH2
#   2. Convergence path comparison (max force vs iteration) for PET-MAD

library(tidyverse)
library(ggthemes)
library(showtext)
library(scales)

font_add_google("Jost", "Jost")
showtext_auto()

teal   <- "#004D40"
coral  <- "#FF655D"
yellow <- "#F1DB4B"
grey80 <- "#333333"

theme_gpr <- theme_minimal(base_family = "Jost", base_size = 12) +
  theme(
    plot.title    = element_text(face = "bold", size = 14),
    plot.subtitle = element_text(color = grey80, size = 10),
    legend.position = "bottom",
    panel.grid.minor = element_blank()
  )

# --- Figure 1: CuH2 Strong Scaling ---

scaling <- tribble(
  ~ranks, ~wall_s,
  1,      26.1,
  2,      14.4,
  4,       8.3,
  8,       4.7,
) |>

# PET-MAD scaling (separate data for second plot panel)
scaling_petmad <- tribble(
  ~ranks, ~wall_s,
  1,      4829.5,
  4,       558.7,
  16,      263.8,
) |>
  mutate(
    speedup = wall_s[1] / wall_s,
    ideal   = ranks
  )

scaling <- scaling |>
  mutate(
    speedup = wall_s[1] / wall_s,
    ideal   = ranks
  )

p1 <- ggplot(scaling, aes(x = ranks)) +
  geom_line(aes(y = ideal), linetype = "dashed", color = "grey60") +
  geom_point(aes(y = speedup), size = 3, color = teal) +
  geom_line(aes(y = speedup), color = teal, linewidth = 0.8) +
  annotate("text", x = 7.5, y = 7.5, label = "ideal",
           color = "grey50", family = "Jost", size = 3.5) +
  scale_x_continuous(breaks = c(1, 2, 4, 8)) +
  scale_y_continuous(breaks = c(1, 2, 4, 6, 8)) +
  labs(
    title    = "Strong Scaling: CuH2 Dimer (218 atoms, EAM)",
    subtitle = "gprd on Threadripper PRO 3955WX",
    x = "MPI ranks",
    y = "Speedup"
  ) +
  theme_gpr +
  coord_equal(xlim = c(1, 8), ylim = c(1, 8))

ggsave("scaling_cuh2.pdf", p1, width = 5, height = 4.5)
ggsave("scaling_cuh2.png", p1, width = 5, height = 4.5, dpi = 300)

# --- Figure 2: PET-MAD convergence path ---

convergence <- tribble(
  ~iteration, ~np1,    ~np4,
  0,          52.18,   52.18,
  1,           8.99,    8.65,
  2,           4.01,    4.08,
  3,           3.75,    4.07,
  4,           3.37,    5.78,
  5,           2.50,    1.70,
  6,           2.80,    0.96,
  7,           2.87,    0.81,
  8,           2.61,    0.26,
  9,           2.57,    0.16,
  10,          4.69,    0.05,
  11,          1.12,    0.02,
  12,          0.55,    0.013,
  13,          0.25,    NA,
  14,          0.065,   NA,
  15,          0.034,   NA,
  16,          0.017,   NA,
) |>
  pivot_longer(cols = c(np1, np4), names_to = "ranks", values_to = "max_force") |>
  mutate(ranks = case_when(
    ranks == "np1" ~ "1 rank",
    ranks == "np4" ~ "4 ranks",
  )) |>
  filter(!is.na(max_force))

p2 <- ggplot(convergence, aes(x = iteration, y = max_force, color = ranks)) +
  geom_point(size = 2.5) +
  geom_line(linewidth = 0.7) +
  geom_hline(yintercept = 0.01, linetype = "dotted", color = "grey40") +
  annotate("text", x = 11, y = 0.015, label = "T_dimer = 0.01",
           color = "grey40", family = "Jost", size = 3, hjust = 0.5) +
  scale_y_log10(labels = label_number(drop0trailing = TRUE)) +
  scale_color_manual(values = c("1 rank" = coral, "4 ranks" = teal)) +
  labs(
    title    = "Convergence: Cyclopentadienyl Radical (PET-MAD-xs)",
    subtitle = "14 atoms, GP-dimer saddle point search",
    x = "Outer relaxation iteration",
    y = "Max force (eV/A)",
    color = NULL
  ) +
  theme_gpr

ggsave("convergence_petmad.pdf", p2, width = 6, height = 4)
ggsave("convergence_petmad.png", p2, width = 6, height = 4, dpi = 300)

message("Figures saved: scaling_cuh2.{pdf,png}, convergence_petmad.{pdf,png}")
