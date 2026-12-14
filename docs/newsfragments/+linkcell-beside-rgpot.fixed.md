A build with do_install off still places liblinkcell and libminimage beside librgpot. The sanitizer job uses that option, and the Morse factory test loads linkcell from that directory.
