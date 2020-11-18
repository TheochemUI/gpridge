import pstats
p = pstats.Stats('profile.dat')
p.sort_stats('time').print_stats(15)
