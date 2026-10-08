Native band searches release their search state before finalizing the
Message Passing Interface (MPI) runtime. Normal shutdown runs process exit
handlers, so profilers can write buffered results.
