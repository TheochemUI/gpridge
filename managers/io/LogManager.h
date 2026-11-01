// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/*
 * Log.h
 *
 *  Created on: 17 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef MANAGERS_IO_LOGMANAGER_H_
#define MANAGERS_IO_LOGMANAGER_H_

#include <iostream>

#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>
#endif

namespace gpr {
namespace io {

/**
 * @brief Responsible for logging.
 */
class LogManager {
public:
    LogManager() { }
    ~LogManager() { }

    /**
     * @brief Writes data to the log.
     * @param data Data.
     * @return Reference to \e this.
     */
    template <typename T>
    inline LogManager& operator<<(const T& data)
    {
#ifdef GPR_LINALG_SCALAPACK
        int rank = 0;
        int init = 0;
        MPI_Initialized(&init);
        if (init) MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank != 0) return *this;
#endif
        std::clog << data;
        return *this;
    }
};

} /* namespace io */
} /* namespace gpr */

#endif /* MANAGERS_IO_LOGMANAGER_H_ */
