Python C-API NEB searches now clear a pending SIDPP initializer request when binding-level argument validation rejects the search. The request can no longer affect the next NEB search on that thread.
