An rgpot potential is no longer cast to its derived type before the constructor of that type runs.
UndefinedBehaviorSanitizer reported the cast as a downcast of an object that was still a `PotentialBase`.
