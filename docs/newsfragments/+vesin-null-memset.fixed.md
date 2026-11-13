A build without `NDEBUG` no longer passes a null pointer to `memset` when the vesin copy in rgpot resets an empty neighbour list.
UndefinedBehaviorSanitizer reported that call as a null pointer passed to an argument declared never to be null.
